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
        def prompt(self, message=None, **kwargs):
            return "hello"

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=40)
    assert repl.prompt_area(FakeSession(), console) == "hello"
    out = buf.getvalue()
    assert out.count("─" * 40) == 2  # a full-width rule above and below
    assert "╭" not in out and "│" not in out  # no corners or walls to misalign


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
