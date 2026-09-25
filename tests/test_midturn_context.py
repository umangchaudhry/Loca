"""A long turn must not run itself out of context.

Before this, nothing reclaimed context *inside* a turn: 25 tool calls each returning
up to `max_output_chars` grew the conversation monotonically and the only defense was
shrinking the response cap. Now the oldest tool results are stubbed out between steps,
then old images, and only then does the main agent compact.
"""

import json
from types import SimpleNamespace

from localagent.agent import PRUNED_PREFIX, _window_chars
from localagent.tools.base import Tool


class BigToolClient:
    """Calls a tool that returns a lot of text, `steps` times, then answers."""

    max_tokens = 8192

    def __init__(self, steps):
        self.steps = steps
        self.i = 0
        self.windows = []

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.windows.append([dict(m) for m in messages])
        self.i += 1
        if self.i <= self.steps:
            return SimpleNamespace(
                content=None, reasoning_content=None, finish_reason=None,
                tool_calls=[SimpleNamespace(
                    id=f"c{self.i}", type="function",
                    # varied, or the repeated-call guard rightly ends the turn
                    function=SimpleNamespace(name="big", arguments=f'{{"n": {self.i}}}'))],
            )
        return SimpleNamespace(content="finished", tool_calls=None, reasoning_content=None,
                               finish_reason=None)


def _add_big_tool(agent, chars=2000):
    agent.registry.add(Tool(
        name="big", description="Returns a lot of text.",
        parameters={"type": "object", "properties": {"n": {"type": "integer"}}},
        run=lambda args, ctx: "D" * chars,
    ))


def test_old_tool_results_are_pruned_and_the_turn_completes(make_agent):
    agent = make_agent(max_context_chars=40000, context_messages=1000)
    _add_big_tool(agent)
    client = BigToolClient(steps=10)
    agent.models._clients[agent.models.default_tier()] = client

    assert agent.run_turn("do the big thing repeatedly") == "finished"

    results = [m for m in agent.main.messages if m.get("role") == "tool"]
    # Pruning alone was enough — the shape of all ten steps is still there, and full
    # summarizing compaction (which drops messages) never had to run.
    assert len(results) == 10
    pruned = [m for m in results if m["content"].startswith(PRUNED_PREFIX)]
    assert pruned, "nothing was pruned despite exceeding the budget"
    # The four most recent results are always kept verbatim.
    assert all(not m["content"].startswith(PRUNED_PREFIX) for m in results[-4:])
    # A pruned stub tells the model how to get the data back.
    assert "Run the tool again" in pruned[0]["content"]


def test_every_request_stayed_within_the_budget(make_agent):
    agent = make_agent(max_context_chars=40000, context_messages=1000)
    _add_big_tool(agent)
    client = BigToolClient(steps=12)
    agent.models._clients[agent.models.default_tier()] = client

    agent.run_turn("go")

    budget = agent.main._window_budget()
    for window in client.windows[1:]:  # the first request is trivially small
        # The newest single message may exceed the budget alone; the rest may not.
        assert _window_chars(window[:-1]) <= budget, "a request outgrew the budget"


def test_transcript_stays_valid_through_pruning(make_agent):
    from tests.test_transcript import assert_transcript_valid

    agent = make_agent(max_context_chars=40000, context_messages=1000)
    _add_big_tool(agent)
    agent.models._clients[agent.models.default_tier()] = BigToolClient(steps=8)

    agent.run_turn("go")

    assert_transcript_valid(agent.main.messages)


def test_under_extreme_pressure_only_the_newest_result_is_protected(make_agent):
    """The system prompt plus tool schemas are already several thousand tokens. When
    protecting four fat results would force a lossy compaction, pruning escalates
    instead — a stub is recoverable, a summary is not.

    The budget is derived from the measured prompt + schema size so the test pins the
    escalation, not the wording of every tool description: a fixed 26000 left ~20 chars
    of slack and broke whenever a description was reworded."""
    agent = make_agent(context_messages=1000)
    _add_big_tool(agent)
    base = _window_chars([agent.main.messages[0]]) + len(json.dumps(agent.registry.schemas()))
    # Room for one fat 2000-char result plus stubs and tool-call scaffolding — never two.
    agent.config.max_context_chars = base + 4000
    client = BigToolClient(steps=6)
    agent.models._clients[agent.models.default_tier()] = client

    assert agent.run_turn("go") == "finished"

    results = [m for m in agent.main.messages if m.get("role") == "tool"]
    assert len(results) == 6  # nothing was dropped by compaction
    assert not results[-1]["content"].startswith(PRUNED_PREFIX)
    assert sum(m["content"].startswith(PRUNED_PREFIX) for m in results) >= 4


def test_images_are_pruned_when_tool_results_are_not_enough(make_agent):
    agent = make_agent(max_context_chars=3000, context_messages=1000)
    runner = agent.main
    runner.turn_user_msg = {"role": "user", "content": "current task"}
    runner.messages.append(runner.turn_user_msg)
    runner.messages.append({
        "role": "user",
        "content": [{"type": "image_url",
                     "image_url": {"url": "data:image/png;base64," + "A" * 40_000}}],
    })
    runner.messages.append({"role": "assistant", "content": "I saw the image."})

    runner._ensure_room(0)

    assert runner.messages[2]["content"].startswith("[image pruned")


def test_the_current_turns_own_image_is_never_pruned(make_agent):
    agent = make_agent(max_context_chars=1000, context_messages=1000)
    runner = agent.main
    parts = [{"type": "text", "text": "what is this"},
             {"type": "image_url",
              "image_url": {"url": "data:image/png;base64," + "B" * 30_000}}]
    runner.turn_user_msg = {"role": "user", "content": parts}
    runner.messages.append(runner.turn_user_msg)

    runner._ensure_room(0)

    assert runner.turn_user_msg["content"] == parts


def test_pruning_is_not_repeated_on_already_pruned_results(make_agent):
    agent = make_agent(max_context_chars=2000, context_messages=1000)
    runner = agent.main
    for i in range(8):
        runner.messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": "big", "arguments": "{}"}}],
        })
        runner.messages.append({"role": "tool", "tool_call_id": f"c{i}", "name": "big",
                                "content": "E" * 3000})

    runner._ensure_room(0)
    stubs = [m["content"] for m in runner.messages if m.get("role") == "tool"]
    runner._ensure_room(0)
    again = [m["content"] for m in runner.messages if m.get("role") == "tool"]

    assert stubs == again  # idempotent: a stub is never re-stubbed into nonsense


def test_subagents_prune_but_never_compact(make_agent, monkeypatch):
    from localagent.agent import AgentRunner

    agent = make_agent(max_context_chars=2000, context_messages=1000)
    monkeypatch.setattr(
        agent, "compact", lambda: (_ for _ in ()).throw(AssertionError("must not compact"))
    )
    runner = AgentRunner(agent, tier=agent.models.default_tier(), system="s",
                         label="sub:x", depth=1)
    for i in range(8):
        runner.messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": "big", "arguments": "{}"}}],
        })
        runner.messages.append({"role": "tool", "tool_call_id": f"c{i}", "name": "big",
                                "content": "F" * 3000})

    runner._ensure_room(0)  # must not raise

    assert any(m["content"].startswith(PRUNED_PREFIX)
               for m in runner.messages if m.get("role") == "tool")
