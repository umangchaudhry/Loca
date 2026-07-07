"""Drive the full agent loop with a fake LLM client — no real model needed.

Verifies the tool-calling loop executes tools and returns the final answer, and
that a tool call emitted as plain text is recovered and still runs.
"""

import json
from types import SimpleNamespace


def _msg(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _tc(name, args):
    return SimpleNamespace(
        id="call1", type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


class FakeClient:
    """Returns scripted messages in order (repeats the last one if over-called)."""

    max_tokens = 8192  # mirrors LLMClient's attribute (base for effort scaling)

    def __init__(self, scripted):
        self.scripted = scripted
        self.i = 0

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None):
        msg = self.scripted[min(self.i, len(self.scripted) - 1)]
        self.i += 1
        return msg


def test_loop_executes_native_tool_call(make_agent, tmp_path):
    (tmp_path / "data.txt").write_text("hello from file")
    agent = make_agent()
    tier = agent.models.default_tier()
    agent.models._clients[tier] = FakeClient([
        _msg(tool_calls=[_tc("read_file", {"path": "data.txt"})]),
        _msg(content="The file says hello."),
    ])

    result = agent.run_turn("read data.txt")

    assert result == "The file says hello."
    tool_msgs = [m for m in agent.main.messages if m.get("role") == "tool"]
    assert any("hello from file" in m["content"] for m in tool_msgs)


def test_loop_recovers_text_tool_call(make_agent, tmp_path):
    (tmp_path / "data.txt").write_text("recovered content")
    agent = make_agent()
    tier = agent.models.default_tier()
    leak = "<function=read_file>\n<parameter=path>\ndata.txt\n</parameter>\n</function>\n</tool_call>"
    agent.models._clients[tier] = FakeClient([
        _msg(content=leak, tool_calls=None),  # tool call leaked as text
        _msg(content="Done reading."),
    ])

    result = agent.run_turn("read it")

    assert result == "Done reading."
    tool_msgs = [m for m in agent.main.messages if m.get("role") == "tool"]
    assert any("recovered content" in m["content"] for m in tool_msgs)
