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
            self.message = None
            self.kwargs = {}

        def prompt(self, message=None, **kwargs):
            self.message = message
            self.kwargs = kwargs
            return "hello"

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=40)
    fake = FakeSession()
    assert repl.prompt_area(fake, console) == "hello"
    out = buf.getvalue()
    assert out.count("─" * 40) == 1  # the closing rule, printed once the toolbar is gone
    assert "╭" not in out and "│" not in out  # no corners or walls to misalign
    # The top rule rides inside the prompt message so it follows the input to
    # the bottom of the screen (a printed rule would stay with the transcript).
    fragments = fake.message()
    assert set(fragments[0][1].rstrip("\n")) == {"─"}
    assert fragments[-1] == ("bold", "› ")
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
    assert "ctx " in lines[1] and "%" in lines[1]  # context fill, as in the web rail


def test_toolbar_survives_a_tool_name_that_looks_like_markup(make_agent, monkeypatch):
    """The working label carries a model-chosen tool name into prompt_toolkit HTML."""
    from prompt_toolkit.formatted_text import to_formatted_text

    agent = make_agent(permission_mode="ask")
    session = repl.build_session(agent, agent.console)
    monkeypatch.setattr(repl, "live_input_active", lambda: True)
    repl.turn_begin()
    repl.turn_progress({"kind": "tool", "index": 0, "name": "<b>x&y", "chars": 10})

    text = "".join(t for _, t in to_formatted_text(session.bottom_toolbar()))

    assert "writing <b>x&y" in text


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
    assert buf.getvalue().count("─" * 40) == 1  # the closing rule still prints


def test_layout_wraps_root_with_flexible_spacer(make_agent):
    # The renderer grants an inline app every row from the cursor to the screen
    # bottom; the spacer soaks up that surplus so the input area sits pinned at
    # the terminal's bottom rows. It must never contribute preferred height
    # (accepted frames collapse) and must outweigh the completion menu's
    # uncapped space reservation.
    from prompt_toolkit.layout.containers import HSplit, Window

    agent = make_agent()
    session = repl.build_session(agent, agent.console)
    root = session.layout.container
    assert isinstance(root, HSplit)
    spacer = root.children[0]
    assert isinstance(spacer, Window)
    dim = spacer.preferred_height(80, 40)
    assert dim.min == 0 and dim.preferred == 0 and dim.weight == 1000
    # Focus stays on the input buffer, and the app runs the wrapped layout.
    assert session.layout.current_buffer is session.default_buffer
    assert session.app.layout is session.layout


def test_done_render_collapses_spacer(make_agent):
    # is_done frames are sized by preferred height alone; the spacer must add
    # nothing, so the accepted prompt collapses back beside the transcript and
    # scrollback stays gap-free. (Measured inside an event loop: computing the
    # buffer window's height lazily kicks off history loading.)
    import asyncio

    agent = make_agent()
    session = repl.build_session(agent, agent.console)
    root = session.layout.container
    inner = root.children[1]

    async def measure():
        return (
            root.preferred_height(80, 40).preferred,
            inner.preferred_height(80, 40).preferred,
        )

    wrapped, unwrapped = asyncio.run(measure())
    assert wrapped == unwrapped


def _grab_first_frame(session):
    """Run a prompt headless and capture (screen height, input cursor row) of
    the first rendered frame, exiting the app immediately after."""
    seen = {}

    def grab(app):
        screen = app.renderer.last_rendered_screen
        if seen or screen is None:
            return  # only the first live frame; the done frame re-fires this
        seen["height"] = screen.height
        seen["row"] = screen.get_cursor_position(app.layout.current_window).y
        app.exit(result="")

    session.app.after_render += grab
    session.prompt(repl._ruled_prompt)
    return seen


def test_input_is_pinned_to_bottom_when_height_is_known(make_agent):
    # DummyOutput reports 40 rows below the cursor, so the renderer grants the
    # app a full 40-row screen; the spacer must push the input to the bottom:
    # spacer 0-35, rule 36, input 37, toolbar rule+info 38-39.
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    agent = make_agent()
    with create_pipe_input() as pipe:
        session = repl.build_session(agent, agent.console, input=pipe, output=DummyOutput())
        seen = _grab_first_frame(session)
    assert seen == {"height": 40, "row": 37}


def test_spacer_collapses_when_height_unknown(make_agent):
    # Terminals where the cursor row can't be learned (no CPR) must render
    # exactly like before the pin: rule on row 0, input right below, no gap
    # (and no toolbar — its height_is_known gate is a pre-existing behavior).
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    class NoCprOutput(DummyOutput):
        def get_rows_below_cursor_position(self):
            raise NotImplementedError

    agent = make_agent()
    with create_pipe_input() as pipe:
        session = repl.build_session(agent, agent.console, input=pipe, output=NoCprOutput())
        seen = _grab_first_frame(session)
    assert seen == {"height": 2, "row": 1}
