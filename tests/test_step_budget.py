"""The step budget is a check-in, not a wall.

A long task used to end mid-work every 25-38 tool calls with "(stopped: reached max
steps)", and the user had to type "continue" to pick it back up (three times in one
real session). An interactive turn now asks and carries on; a turn nobody can be
asked about stops with a progress summary; a model stuck repeating one call is
nudged, then stopped.
"""

from types import SimpleNamespace

import pytest

import localagent.agent as agent_mod
from localagent import repl
from localagent.tools.base import Tool


def _call(name="noop", args="{}", n=0):
    return SimpleNamespace(id=f"c{n}", type="function",
                           function=SimpleNamespace(name=name, arguments=args))


class Scripted:
    """Tool calls for ``work`` steps (distinct args unless ``same``), then an answer.
    A request without tools is the wrap-up and gets the summary."""

    max_tokens = 8192

    def __init__(self, work, same=False):
        self.work, self.same, self.calls, self.wrapups = work, same, 0, 0

    def chat(self, messages, tools=None, **kw):
        if tools is None:
            self.wrapups += 1
            return SimpleNamespace(content="DONE: a. LEFT: b. NEXT: c.", tool_calls=None,
                                   reasoning_content=None, finish_reason="stop")
        self.calls += 1
        if self.calls <= self.work:
            args = "{}" if self.same else f'{{"i": {self.calls}}}'
            return SimpleNamespace(content=None, reasoning_content=None, finish_reason=None,
                                   tool_calls=[_call(args=args, n=self.calls)])
        return SimpleNamespace(content="all finished", tool_calls=None,
                               reasoning_content=None, finish_reason="stop")


@pytest.fixture
def agent(make_agent):
    def _make(client, **cfg):
        a = make_agent(**cfg)
        a.registry.add(Tool(name="noop", description="Does nothing.",
                            parameters={"type": "object", "properties": {"i": {"type": "integer"}}},
                            run=lambda args, ctx: "ok"))
        a.models._clients[a.models.default_tier()] = client
        return a
    return _make


def _answers(monkeypatch, *choices):
    asked = []
    queue = list(choices)
    monkeypatch.setattr(agent_mod, "can_ask_user", lambda: True)

    def select(console, title, options, default=0):
        asked.append(title)
        return queue.pop(0)

    monkeypatch.setattr(repl, "select", select)
    return asked


def test_an_interactive_turn_checks_in_and_keeps_going(agent, monkeypatch):
    client = Scripted(work=5)
    a = agent(client, max_steps=2)
    asked = _answers(monkeypatch, 0, 0)  # "keep going" twice

    result = a.run_turn("long task")

    assert result == "all finished" and a.main.incomplete is False
    assert len(asked) == 2 and "used 2 tool-call steps" in asked[0]


def test_dont_ask_again_runs_to_the_end(agent, monkeypatch):
    client = Scripted(work=8)
    a = agent(client, max_steps=2)
    asked = _answers(monkeypatch, 1)

    assert a.run_turn("long task") == "all finished"
    assert len(asked) == 1


def test_stopping_ends_with_a_progress_summary(agent, monkeypatch):
    client = Scripted(work=10)
    a = agent(client, max_steps=2)
    _answers(monkeypatch, 2)

    result = a.run_turn("long task")

    assert result == "DONE: a. LEFT: b. NEXT: c." and a.main.incomplete is True
    assert client.wrapups == 1
    # the report is in the history, so "continue" picks up from it
    assert a.main.messages[-1] == {"role": "assistant", "content": result}


def test_a_turn_nobody_can_be_asked_about_stops_with_a_summary(agent, monkeypatch):
    monkeypatch.setattr(agent_mod, "can_ask_user", lambda: False)
    client = Scripted(work=10)
    a = agent(client, max_steps=2)

    result = a.run_turn("long task")

    assert result.startswith("DONE:") and a.main.incomplete is True


def test_a_repeated_call_is_nudged_then_stopped(agent, monkeypatch):
    monkeypatch.setattr(agent_mod, "can_ask_user", lambda: True)
    client = Scripted(work=50, same=True)
    a = agent(client, max_steps=100)

    result = a.run_turn("loop")

    assert client.calls == agent_mod.REPEAT_STOP_AT  # stopped, not 50 calls
    assert result.startswith("DONE:") and a.main.incomplete is True
    tool_results = [m["content"] for m in a.main.messages if m.get("role") == "tool"]
    assert "3 times in a row" in tool_results[agent_mod.REPEAT_NUDGE_AT - 1]
    assert "times in a row" not in tool_results[0]


def test_varied_calls_are_not_mistaken_for_a_loop(agent, monkeypatch):
    monkeypatch.setattr(agent_mod, "can_ask_user", lambda: True)
    client = Scripted(work=12)
    a = agent(client, max_steps=100)

    assert a.run_turn("real work") == "all finished"


def test_rerunning_a_command_whose_output_changes_is_progress(agent, monkeypatch):
    """Running the tests after each edit is the same call with a new result."""
    monkeypatch.setattr(agent_mod, "can_ask_user", lambda: True)
    client = Scripted(work=8, same=True)
    a = agent(client, max_steps=100)
    runs = iter(range(100))
    a.registry.add(Tool(name="noop", description="Changes each time.",
                        parameters={"type": "object", "properties": {}},
                        run=lambda args, ctx: f"run {next(runs)}"))

    assert a.run_turn("fix until green") == "all finished"


def test_polling_a_background_job_is_not_a_loop(agent, monkeypatch):
    monkeypatch.setattr(agent_mod, "can_ask_user", lambda: True)
    client = Scripted(work=8, same=True)
    a = agent(client, max_steps=100)
    a.registry.add(Tool(name="check_background", description="Still running.",
                        parameters={"type": "object", "properties": {}},
                        run=lambda args, ctx: "still running"))
    orig = client.chat

    def chat(messages, tools=None, **kw):
        msg = orig(messages, tools=tools, **kw)
        for tc in msg.tool_calls or []:
            tc.function.name = "check_background"
        return msg

    client.chat = chat

    assert a.run_turn("wait for the build") == "all finished"
