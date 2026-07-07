import sys
from types import SimpleNamespace

from localagent import repl


def test_cycle_mode(make_agent):
    agent = make_agent(permission_mode="ask")
    assert repl.current_mode_label(agent) == "ask"
    assert repl.cycle_mode(agent) == "auto"
    assert repl.current_mode_label(agent) == "auto"
    assert repl.cycle_mode(agent) == "plan"
    assert agent.plan_mode is True
    assert repl.cycle_mode(agent) == "ask"
    assert agent.plan_mode is False
    assert agent.permissions.mode == "ask"


def test_apply_mode_plan_then_back(make_agent):
    agent = make_agent(permission_mode="auto")
    repl.apply_mode(agent, "plan")
    assert agent.plan_mode is True
    repl.apply_mode(agent, "auto")
    assert agent.plan_mode is False and agent.permissions.mode == "auto"


def test_run_turn_interruptible_non_tty_just_runs(make_agent, monkeypatch):
    # Without a TTY, it must run the turn directly (no raw-mode/listener).
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    agent = make_agent()
    ran = {"v": False}
    result = repl.run_turn_interruptible(lambda: ran.__setitem__("v", True), agent.console)
    assert result == "ok" and ran["v"] is True


def test_build_session_constructs(make_agent):
    # Should return a PromptSession (prompt_toolkit is a dependency) without error.
    session = repl.build_session(make_agent(), make_agent().console)
    assert session is not None


def test_suspend_interrupt_is_noop_when_inactive():
    # With no turn running, the context manager must just yield without error.
    with repl.suspend_interrupt():
        pass


def test_prompt_area_draws_rules_and_returns_text():
    import io

    from rich.console import Console

    class FakeSession:
        def __init__(self):
            self.kwargs = {}

        def prompt(self, message=None, **kwargs):
            self.kwargs = kwargs
            return "hello"

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=40)
    fake = FakeSession()
    assert repl.prompt_area(fake, console) == "hello"
    out = buf.getvalue()
    assert out.count("─" * 40) == 2  # a full-width rule above and below
    assert "╭" not in out and "│" not in out  # no corners or walls to misalign
    # The empty input shows dim guide text so people know to type there.
    assert fake.kwargs.get("placeholder") == [("class:placeholder", repl.PLACEHOLDER)]


def test_input_window_height_is_capped_at_content(make_agent):
    # prompt_toolkit's inline renderer extends the app to the screen bottom;
    # without a max height the input window absorbs every spare row as a huge
    # blank block between the input line and the toolbar (regression: the
    # "typing area is huge" bug). Idle => capped at one line.
    from prompt_toolkit.document import Document

    agent = make_agent()
    session = repl.build_session(agent, agent.console)
    assert session._get_default_buffer_control_height().max == 1
    # reset() swaps the document without firing completion handlers (which
    # would need a running event loop).
    session.default_buffer.reset(document=Document("line one\nline two"))
    assert session._get_default_buffer_control_height().max == 2


def test_toolbar_renders_rule_then_info_line(make_agent):
    from prompt_toolkit.formatted_text import to_formatted_text

    agent = make_agent(permission_mode="ask")
    session = repl.build_session(agent, agent.console)
    text = "".join(t for _, t in to_formatted_text(session.bottom_toolbar()))
    lines = text.split("\n")
    assert len(lines) == 2
    assert set(lines[0]) == {"─"}  # first line: the input area's bottom rule
    assert "mode: ask" in lines[1] and "shift+tab" in lines[1]  # info below it


def test_prompt_area_closes_rule_on_interrupt():
    import io

    from rich.console import Console

    class FakeSession:
        def prompt(self, message=None, **kwargs):
            raise KeyboardInterrupt

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=40)
    try:
        repl.prompt_area(FakeSession(), console)
    except KeyboardInterrupt:
        pass
    assert buf.getvalue().count("─" * 40) == 2  # never leaves a dangling open rule
