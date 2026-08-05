"""Untrusted text must never be parsed as Rich markup.

Model output, tool arguments, file contents and exception messages all routinely
contain bracket sequences — `[/INST]` from a local model's chat template, a regex
like `[/\\]`, a file that documents Rich markup. Rich raises MarkupError on a
closing tag with no opener, and the crash used to abort the turn *after* the
assistant's tool_calls message was stored but *before* its tool result, leaving a
transcript every later request would choke on.

Every payload below is a string Rich would reject if it were parsed as markup.
"""

import io
import json
from types import SimpleNamespace

import pytest
from rich.console import Console

from localagent.display import err_line, safe

# Each of these raises MarkupError when printed as markup.
PAYLOADS = ["[/red]", "[/INST]", "[/]", "text [/dim] more"]


def _console(color: bool = False):
    # Markup is parsed either way; plain output (color=False) keeps assertions readable.
    return Console(file=io.StringIO(), force_terminal=color, width=100, highlight=False)


def _msg(content=None, tool_calls=None, reasoning_content=None):
    return SimpleNamespace(
        content=content, tool_calls=tool_calls, reasoning_content=reasoning_content,
        finish_reason=None,
    )


def _tc(name, args, call_id="call1"):
    return SimpleNamespace(
        id=call_id, type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


class FakeClient:
    max_tokens = 8192

    def __init__(self, scripted):
        self.scripted = scripted
        self.i = 0

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None):
        msg = self.scripted[min(self.i, len(self.scripted) - 1)]
        self.i += 1
        return msg


@pytest.mark.parametrize("payload", PAYLOADS)
def test_markup_payloads_would_raise_unescaped(payload):
    """Guards the guard: if Rich ever stops raising, these tests prove nothing."""
    with pytest.raises(Exception):
        _console().print(f"[dim]{payload}[/dim]")


@pytest.mark.parametrize("payload", PAYLOADS)
def test_safe_and_err_line_render(payload):
    console = _console()
    console.print(f"[dim]{safe(payload)}[/dim]")
    console.print(err_line(RuntimeError(payload)))
    out = console.file.getvalue()
    assert out.count(payload) == 2  # printed literally, both times


@pytest.mark.parametrize("payload", PAYLOADS)
def test_tool_arg_containing_markup_completes_the_turn(make_agent, tmp_path, payload):
    """The confirmed-critical path: a bracket in a tool argument used to kill the turn."""
    target = tmp_path / "note.txt"
    target.write_text(f"before {payload} after\n")
    agent = make_agent()
    tier = agent.models.default_tier()
    agent.models._clients[tier] = FakeClient([
        _msg(tool_calls=[_tc("read_file", {"path": "note.txt"})]),
        _msg(tool_calls=[_tc("edit_file", {
            "path": "note.txt", "old_string": payload, "new_string": "REPLACED",
        }, call_id="call2")]),
        _msg(content="done"),
    ])

    result = agent.run_turn(f"replace {payload} in note.txt")

    assert result == "done"
    assert "REPLACED" in target.read_text()
    # Transcript invariant: every assistant tool_calls id has a matching result.
    called = [
        tc["id"]
        for m in agent.main.messages
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    ]
    answered = [m["tool_call_id"] for m in agent.main.messages if m.get("role") == "tool"]
    assert called and called == answered


@pytest.mark.parametrize("payload", PAYLOADS)
def test_subagent_answer_containing_markup_is_printed_literally(make_agent, payload):
    from localagent.agent import AgentRunner

    agent = make_agent()
    console = _console()
    agent.console = console
    tier = agent.models.default_tier()
    agent.models._clients[tier] = FakeClient([_msg(content=f"report {payload}")])
    runner = AgentRunner(agent, tier=tier, system="sys", label=f"sub:{tier}", depth=1, tag="A1")

    out = runner.run("do a thing")

    assert payload in out
    assert "A1" in console.file.getvalue()


@pytest.mark.parametrize("payload", PAYLOADS)
def test_panels_render_untrusted_text(make_agent, payload, monkeypatch):
    """present_plan / ask_user / update_todos wrap model text in a Panel."""
    from localagent.tools import agents as agent_tools

    agent = make_agent()
    ctx = agent.registry.ctx
    ctx.console = _console()
    monkeypatch.setattr(agent_tools.sys.stdin, "isatty", lambda: False, raising=False)

    assert "presented" in agent_tools._present_plan({"plan": f"1. fix {payload}"}, ctx)
    assert "non-interactive" in agent_tools._ask_user({"question": f"what about {payload}?"}, ctx)
    agent_tools._update_todos({"todos": [{"content": payload, "status": "pending"}]}, ctx)


@pytest.mark.parametrize("payload", PAYLOADS)
def test_memory_panel_renders_untrusted_file(make_agent, tmp_path, payload, monkeypatch):
    from localagent import cli

    agent = make_agent()
    (tmp_path / "AGENTS.md").write_text(f"# Notes\n{payload}\n")
    monkeypatch.setattr(cli, "console", _console())

    cli._slash(agent, "/memory")

    assert "Notes" in cli.console.file.getvalue()
