"""The stored conversation must stay structurally valid.

OpenAI-style chat requires every assistant ``tool_calls`` entry to be followed by a
``role: tool`` message carrying the same id; llama.cpp's chat templates raise when
one is missing. So a turn that dies between "asked for a tool" and "tool answered"
must not be able to poison every later request — the tool runner always writes a
result, and a repair pass patches holes left by interrupts.
"""

import json
from types import SimpleNamespace

import pytest

from localagent.agent import INTERRUPTED_RESULT, repair_tool_transcript


def assert_transcript_valid(messages):
    """Every assistant tool_calls id is answered, in order, before the next turn."""
    i = 0
    while i < len(messages):
        calls = messages[i].get("tool_calls") if messages[i].get("role") == "assistant" else None
        if not calls:
            assert messages[i].get("role") != "tool" or i > 0, "transcript starts with a result"
            i += 1
            continue
        j = i + 1
        answered = []
        while j < len(messages) and messages[j].get("role") == "tool":
            answered.append(messages[j]["tool_call_id"])
            j += 1
        assert [c["id"] for c in calls] == answered, (
            f"tool_calls at {i} expected {[c['id'] for c in calls]}, got {answered}"
        )
        i = j


def _msg(content=None, tool_calls=None):
    return SimpleNamespace(
        content=content, tool_calls=tool_calls, reasoning_content=None, finish_reason=None
    )


def _tc(name, arguments, call_id="call1"):
    return SimpleNamespace(
        id=call_id, type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class FakeClient:
    max_tokens = 8192

    def __init__(self, scripted):
        self.scripted = scripted
        self.i = 0
        self.windows = []

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.windows.append([dict(m) for m in messages])
        msg = self.scripted[min(self.i, len(self.scripted) - 1)]
        self.i += 1
        return msg


def _assistant(call_id="call1", name="read_file"):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": name, "arguments": "{}"}}
        ],
    }


# --- repair pass -------------------------------------------------------------

def test_repair_fills_a_dangling_call():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                _assistant()]

    assert repair_tool_transcript(messages) == 1

    assert messages[-1]["role"] == "tool"
    assert messages[-1]["tool_call_id"] == "call1"
    assert "interrupted" in messages[-1]["content"]
    assert_transcript_valid(messages)


def test_repair_fills_only_the_missing_id_of_a_multi_call_step():
    step = _assistant()
    step["tool_calls"].append(
        {"id": "call2", "type": "function", "function": {"name": "grep", "arguments": "{}"}}
    )
    messages = [
        {"role": "system", "content": "s"},
        step,
        {"role": "tool", "tool_call_id": "call1", "name": "read_file", "content": "ok"},
        {"role": "user", "content": "next"},
    ]

    assert repair_tool_transcript(messages) == 1

    assert messages[3] == {
        "role": "tool", "tool_call_id": "call2", "name": "grep", "content": INTERRUPTED_RESULT,
    }
    assert messages[4]["role"] == "user"  # the following turn is undisturbed
    assert_transcript_valid(messages)


def test_repair_is_a_no_op_on_a_healthy_transcript():
    messages = [
        {"role": "system", "content": "s"},
        _assistant(),
        {"role": "tool", "tool_call_id": "call1", "name": "read_file", "content": "ok"},
        {"role": "assistant", "content": "done"},
    ]
    before = json.dumps(messages)

    assert repair_tool_transcript(messages) == 0
    assert json.dumps(messages) == before


def test_next_turn_repairs_what_an_interrupt_left_behind(make_agent):
    agent = make_agent()
    tier = agent.models.default_tier()
    agent.main.messages.append({"role": "user", "content": "do it"})
    agent.main.messages.append(_assistant())  # interrupted here
    client = FakeClient([_msg(content="recovered")])
    agent.models._clients[tier] = client

    agent.run_turn("what happened?")

    assert_transcript_valid(agent.main.messages)
    assert any(INTERRUPTED_RESULT in m.get("content", "") for m in agent.main.messages)
    # The model was actually shown the repaired window, not just the stored copy.
    assert any(
        m.get("role") == "tool" and INTERRUPTED_RESULT in m["content"]
        for m in client.windows[0]
    )


# --- the tool runner never leaves a hole -------------------------------------

@pytest.mark.parametrize(
    "arguments, expected",
    [
        ("[1, 2]", "must be a JSON object"),
        ("null", "must be a JSON object"),
        ('"path"', "must be a JSON object"),
        ('{"path": "a.txt"', "not valid JSON"),
    ],
)
def test_bad_argument_shapes_answer_the_call_and_teach(make_agent, arguments, expected):
    agent = make_agent()
    tier = agent.models.default_tier()
    agent.models._clients[tier] = FakeClient([
        _msg(tool_calls=[_tc("read_file", arguments)]),
        _msg(content="ok"),
    ])

    assert agent.run_turn("read something") == "ok"

    results = [m for m in agent.main.messages if m.get("role") == "tool"]
    assert len(results) == 1 and expected in results[0]["content"]
    assert_transcript_valid(agent.main.messages)


def test_a_tool_that_explodes_still_answers_its_call(make_agent, monkeypatch):
    agent = make_agent()
    tier = agent.models.default_tier()
    agent.models._clients[tier] = FakeClient([
        _msg(tool_calls=[_tc("read_file", '{"path": "x"}')]),
        _msg(content="ok"),
    ])
    # Break the layer *below* ToolRegistry.execute's own error handling.
    monkeypatch.setattr(
        agent.registry, "execute", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    assert agent.run_turn("read x") == "ok"

    results = [m for m in agent.main.messages if m.get("role") == "tool"]
    assert len(results) == 1 and "boom" in results[0]["content"]
    assert_transcript_valid(agent.main.messages)


# --- recovered-call argument shapes ------------------------------------------

def test_recovery_coerces_non_object_arguments():
    from localagent.toolcalls import recover_tool_calls

    calls = recover_tool_calls('<tool_call>{"name": "grep", "arguments": [1, 2]}</tool_call>')

    assert len(calls) == 1 and calls[0].function.name == "grep"
    assert json.loads(calls[0].function.arguments) == {}


def test_recovery_reads_json_inside_an_xml_function_tag():
    from localagent.toolcalls import recover_tool_calls

    calls = recover_tool_calls('<function=read_file>{"path": "a.txt"}</function>')

    assert len(calls) == 1
    assert json.loads(calls[0].function.arguments) == {"path": "a.txt"}
