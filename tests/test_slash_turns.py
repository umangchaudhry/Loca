"""A slash command that needs a model turn is still a turn.

`/code-review` (a skill) and `/review` (a custom command) used to run inline inside
the command handler, which skipped everything a typed message gets: the live input
area, Esc-to-interrupt, the status line, the completion bell, and the per-turn
autosave. A Ctrl-C during one had no handler anywhere above it and ended the process
with a traceback mid-session (reproduced against a real session before this fix).

`_slash` now hands the turn back to `_interactive`, which runs every turn the same way.
"""

import io
import signal

import pytest
from rich.console import Console

from localagent.cli import HELP, PendingTurn, _install_signal_handlers, _slash


def _skill(tmp_path, name="demo", body="Do the demo thing."):
    d = tmp_path / ".loca" / "skills" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: A demo skill.\n---\n\n{body}\n", encoding="utf-8"
    )


def _command(tmp_path, name="review", body="Review $ARGUMENTS please."):
    d = tmp_path / ".loca" / "commands"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.md").write_text(
        f"---\ndescription: A demo command.\n---\n{body}\n", encoding="utf-8"
    )


def test_a_skill_is_handed_back_as_a_pending_turn(make_agent, tmp_path):
    _skill(tmp_path)
    agent = make_agent()
    ran = []
    agent.run_skill = lambda name, arg: ran.append((name, arg)) or "done"

    outcome = _slash(agent, "/demo extra args")

    assert isinstance(outcome, PendingTurn)
    assert ran == []  # nothing ran inside the command handler...
    outcome.run()
    assert ran == [("demo", "extra args")]  # ...it runs on the live-turn path


def test_a_custom_command_is_handed_back_as_a_pending_turn(make_agent, tmp_path):
    _command(tmp_path)
    agent = make_agent()
    prompts = []
    agent.run_turn = lambda content: prompts.append(content) or "done"

    outcome = _slash(agent, "/review the parser")

    assert isinstance(outcome, PendingTurn)
    assert prompts == []
    outcome.run()
    assert prompts and "the parser" in prompts[0]


def test_builtin_commands_and_unknown_names_are_not_turns(make_agent):
    agent = make_agent()

    assert _slash(agent, "/todos") is True
    assert _slash(agent, "/no-such-command") is True
    assert _slash(agent, "/exit") is False


def test_help_renders_every_argument_placeholder():
    """Rich parses `[...]` as style markup, so `/mode [m]` rendered as `/mode` and
    "Run with /<skill-name> [args]" lost its argument — on the most-read screen."""
    console = Console(file=io.StringIO(), force_terminal=False, width=100)
    console.print(HELP)
    out = console.file.getvalue()

    for placeholder in (
        "/mode [m]", "/plan [on|off]", "/effort [level]", "/tier [name]",
        "/model [name]", "/save [name]", "/resume [name]", "/<skill-name> [args]",
    ):
        assert placeholder in out, f"{placeholder} was eaten by markup"
    assert "[bold]" not in out  # real style tags still styled, not printed


def test_help_documents_the_keys_including_the_thinking_toggle():
    console = Console(file=io.StringIO(), force_terminal=False, width=100)
    console.print(HELP)
    out = console.file.getvalue()

    assert "Ctrl-O" in out and "thinking" in out
    assert "Shift+Tab" in out and "Esc" in out


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform")
def test_hangup_unwinds_so_cleanup_runs():
    """A closed terminal used to kill the process outright, leaving a 20+GB
    llama-server resident because no `finally` or atexit hook ever ran."""
    previous = {s: signal.getsignal(s) for s in (signal.SIGHUP, signal.SIGTERM)}
    try:
        _install_signal_handlers()
        handler = signal.getsignal(signal.SIGHUP)
        assert callable(handler)
        with pytest.raises(SystemExit) as exc:
            handler(signal.SIGHUP, None)
        assert exc.value.code == 128 + signal.SIGHUP
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
