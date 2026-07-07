"""The input area stays live while a turn runs: typing queues the next message,
Shift+Tab cycles mode, Esc interrupts the worker, and mid-turn prompts can still
borrow stdin (suspend_interrupt). Driven headless with prompt_toolkit's pipe
input + dummy output; the worker is a controlled fake standing in for a turn."""

import io
import time

from rich.console import Console

from localagent import repl


def _console():
    return Console(file=io.StringIO(), force_terminal=False)


def _run_live(make_agent, send_text, work, **agent_kw):
    """Drive a _LiveTurn: feed `send_text` into the prompt, run `work(ctrl, agent)`
    as the turn worker, return (ctrl, agent, console)."""
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    agent = make_agent(**agent_kw)
    console = _console()
    with create_pipe_input() as pipe:
        session = repl.build_session(agent, console, input=pipe, output=DummyOutput())
        ctrl = repl._LiveTurn(session, console)
        repl._ACTIVE = ctrl
        try:
            if send_text:
                pipe.send_text(send_text)
            ctrl.start(lambda: work(ctrl, agent))
            ctrl.run()
        finally:
            repl._ACTIVE = None
    return ctrl, agent, console


def _wait(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_fast_worker_does_not_hang_the_prompt(make_agent):
    # The worker can finish before the prompt app even starts; the done-nudge
    # must retry until the main thread acknowledges, or run() blocks forever.
    ctrl, _, _ = _run_live(make_agent, send_text=None, work=lambda c, a: None)
    assert ctrl.status == "ok" and ctrl.queued == []


def test_typing_enter_queues_message_while_working(make_agent):
    def work(ctrl, agent):
        assert _wait(lambda: ctrl.queued)  # worker keeps running until queued

    ctrl, _, console = _run_live(make_agent, "fix the tests too\r", work)
    assert ctrl.queued == ["fix the tests too"]
    assert ctrl.status == "ok"
    assert "(queued) fix the tests too" in console.file.getvalue()


def test_shift_tab_cycles_mode_mid_turn(make_agent):
    def work(ctrl, agent):
        assert _wait(lambda: repl.current_mode_label(agent) == "auto")

    _, agent, _ = _run_live(make_agent, "\x1b[Z", work, permission_mode="ask")
    assert agent.permissions.mode == "auto"  # ask → auto, applied mid-turn


def test_esc_interrupts_the_worker(make_agent):
    state = {"interrupted": False}

    def work(ctrl, agent):
        try:
            _wait(lambda: False)  # run until the async KeyboardInterrupt lands
        except KeyboardInterrupt:
            state["interrupted"] = True
            raise

    ctrl, _, console = _run_live(make_agent, "\x1b", work)
    assert state["interrupted"] is True
    assert ctrl.status == "interrupted"
    assert "Interrupted" in console.file.getvalue()


def test_esc_discards_queued_messages(make_agent):
    def work(ctrl, agent):
        try:
            _wait(lambda: False)
        except KeyboardInterrupt:
            raise

    ctrl, _, console = _run_live(make_agent, "later message\r\x1b", work)
    assert ctrl.queued == []  # interrupt means stop — don't fire queued turns
    assert "discarded 1 queued message" in console.file.getvalue()


def test_suspend_hands_stdin_to_worker_and_resumes(make_agent):
    state = {"suspended": False}

    def work(ctrl, agent):
        with repl.suspend_interrupt():  # what a permission ask does mid-turn
            state["suspended"] = True

    ctrl, _, _ = _run_live(make_agent, send_text=None, work=work)
    assert state["suspended"] is True
    assert ctrl.status == "ok"


def test_draft_survives_the_turn(make_agent):
    def work(ctrl, agent):
        # Wait until the typed (unsubmitted) text is in the prompt buffer.
        assert _wait(lambda: ctrl.session.default_buffer.text == "half a thought")

    ctrl, _, _ = _run_live(make_agent, "half a thought", work)
    assert ctrl.draft == "half a thought"  # carried into the next idle prompt


def test_run_turn_live_falls_back_without_session(make_agent, monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    ran = {"v": False}
    result = repl.run_turn_live(None, lambda: ran.__setitem__("v", True), _console())
    assert result is None and ran["v"] is True


class _FakeProxy:
    def __init__(self, app_running):
        self.writes = []
        self._running = app_running
        self.app_session = SimpleNamespace_app(self)

    def write(self, data):
        self.writes.append(data)

    def flush(self):
        pass

    def isatty(self):
        return True


def SimpleNamespace_app(proxy):
    class _App:
        @property
        def is_running(self):
            return proxy._running

    class _Session:
        app = _App()

    return _Session()


def test_line_writer_holds_partial_lines_while_app_runs():
    proxy = _FakeProxy(app_running=True)
    w = repl._CompleteLineWriter(proxy)
    w.write("token ")
    w.flush()
    assert proxy.writes == []  # partial line held — no mid-line prompt repaint
    w.write("stream\nnext ")
    w.flush()
    assert proxy.writes == ["token stream\n"]  # complete line released
    w.close_tail()
    assert proxy.writes == ["token stream\n", "next \n"]  # tail flushed at turn end


def test_line_writer_passes_through_when_no_app():
    # With the prompt suspended (permission ask), a newline-less prompt like
    # "…[y/n/a] (n): " must be visible immediately.
    proxy = _FakeProxy(app_running=False)
    w = repl._CompleteLineWriter(proxy)
    w.write("Run shell command? [y/n/a] (n): ")
    w.flush()
    assert proxy.writes == ["Run shell command? [y/n/a] (n): "]
