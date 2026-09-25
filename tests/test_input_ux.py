"""Input-area behavior: cancel keys, the working indicator, and typing ergonomics.

Ctrl-C during a turn used to hit prompt_toolkit's default binding and quit Loca,
destroying an unsaved conversation — the single worst key in the interface, since
Ctrl-C is muscle memory for "stop this". Multi-line input, paste collapsing and
@-path completion were simply absent.
"""

import io
import time

import pytest
from rich.console import Console

from localagent import repl


def _console():
    return Console(file=io.StringIO(), force_terminal=False)


def _run_live(make_agent, send_text, work, **agent_kw):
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


# --- the working indicator ---------------------------------------------------

def test_working_text_reports_phase_and_elapsed_time():
    turn = repl.SimpleNamespace(started=100.0, phase="thinking", tokens=0)

    assert repl.working_text(turn, now=112.0) == "✻ thinking · 12s"


def test_working_text_adds_throughput_once_tokens_arrive():
    turn = repl.SimpleNamespace(started=100.0, phase="writing", tokens=60)

    text = repl.working_text(turn, now=103.0)

    assert "✻ writing" in text and "60 tok" in text and "20 tok/s" in text


def test_working_text_survives_a_zero_elapsed_time():
    turn = repl.SimpleNamespace(started=100.0, phase="thinking", tokens=5)

    assert "tok/s" in repl.working_text(turn, now=100.0)  # no division by zero


def test_turn_helpers_track_state():
    repl.turn_begin()
    repl.turn_phase("run_shell")
    repl.turn_tokens(10)
    repl.turn_tokens(5)

    assert repl.TURN.phase == "run_shell"
    assert repl.TURN.tokens == 15
    assert repl.TURN.started > 0


def test_prompt_reading_shows_progress_then_hands_over_to_thinking():
    repl.turn_begin()
    repl.turn_progress({"kind": "prefill", "done": 1200, "total": 2621})

    assert repl.TURN.phase == "reading"
    assert repl.turn_label() == "reading 1.2k/2.6k tok"

    repl.turn_progress({"kind": "prefill", "done": 2621, "total": 2621})

    assert repl.TURN.phase == "thinking" and repl.TURN.prefill is None


def test_a_tool_call_being_written_is_named_and_sized():
    """The long silent stretch: a whole-file write streams no text for minutes."""
    repl.turn_begin()
    repl.turn_phase("thinking")
    repl.turn_progress({"kind": "tool", "index": 0, "name": "run_shell", "chars": 40})
    repl.turn_progress({"kind": "tool", "index": 0, "name": "run_shell", "chars": 3200})

    assert repl.turn_label() == "writing run_shell · 3.2k chars"
    assert repl.TURN.tokens == 800  # the arguments count as generated tokens

    repl.turn_phase("running", tool="run_shell")

    assert repl.turn_label() == "running run_shell"


def test_the_servers_measured_speed_replaces_the_wall_clock_estimate():
    repl.turn_begin()
    repl.turn_tokens(60)
    repl.turn_progress({"kind": "timings", "prompt_tps": 51.2, "gen_tps": 6.98, "gen_tokens": 207})
    repl.TURN.started = 100.0

    assert "7 tok/s" in repl.working_text(repl.TURN, now=103.0)


def test_a_few_token_response_does_not_set_a_noisy_speed():
    repl.turn_begin()
    repl.turn_progress({"kind": "timings", "gen_tps": 1000000.0, "gen_tokens": 1})

    assert repl.TURN.gen_tps is None


# --- cancel keys -------------------------------------------------------------

def test_ctrl_c_during_a_turn_cancels_instead_of_quitting(make_agent):
    """The regression that mattered most: one keystroke used to end the session."""
    def work(ctrl, agent):
        assert _wait(lambda: ctrl.interrupted)

    ctrl, _, console = _run_live(make_agent, "\x03", work)

    assert ctrl.interrupted is True
    assert ctrl.exit_requested is False
    assert "Interrupting" in console.file.getvalue()


def test_ctrl_c_twice_quits(make_agent):
    def work(ctrl, agent):
        assert _wait(lambda: ctrl.interrupted)
        time.sleep(0.3)  # stay alive for the second press

    with pytest.raises(repl.ReplExit):
        _run_live(make_agent, "\x03\x03", work)


def test_the_quit_window_is_timestamped_not_a_latch(make_agent):
    """Two presses minutes apart are two separate intentions, so the second press only
    quits when it lands inside DOUBLE_TAP_SECONDS."""
    def work(ctrl, agent):
        assert _wait(lambda: ctrl.interrupted)

    ctrl, _, _ = _run_live(make_agent, "\x03", work)

    assert ctrl.last_ctrl_c > 0
    assert time.monotonic() - ctrl.last_ctrl_c < repl.DOUBLE_TAP_SECONDS


def test_a_second_escape_closes_the_model_stream(make_agent, monkeypatch):
    """A worker blocked reading the socket can't see an async exception until the next
    token, so the second press closes the response to unblock it."""
    from localagent import streams

    closed = []
    monkeypatch.setattr(streams, "cancel_all", lambda: closed.append(True) or 1)

    def work(ctrl, agent):
        # Stand in for a thread blocked reading the model socket: the injected
        # KeyboardInterrupt arrives, but the read (here, the wait) is not over.
        for _ in range(200):
            try:
                if closed:
                    return
                time.sleep(0.01)
            except KeyboardInterrupt:
                continue

    ctrl, _, console = _run_live(make_agent, "\x1b\x1b", work)

    assert closed == [True]
    assert "esc again to force" in console.file.getvalue()


def test_streams_registry_closes_and_reports():
    from localagent import streams

    class FakeStream:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    stream = FakeStream()
    streams.register(stream)

    assert streams.cancel_all() == 1
    assert stream.closed is True
    assert streams.cancel_all() == 0  # the registry emptied


def test_a_stream_that_refuses_to_close_does_not_break_cancellation():
    from localagent import streams

    class Stubborn:
        def close(self):
            raise RuntimeError("already consumed")

    streams.register(Stubborn())

    assert streams.cancel_all() == 0  # counted as not closed, but no exception escapes


# --- typing ergonomics -------------------------------------------------------

def test_a_large_paste_is_collapsed_and_expanded_on_submit(make_agent):
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    agent = make_agent()
    body = "\n".join(f"line {i}" for i in range(40))
    with create_pipe_input() as pipe:
        session = repl.build_session(agent, _console(), input=pipe, output=DummyOutput())
        session.loca.pastes.append(body)
        marker = f"[pasted #1, {body.count(chr(10)) + 1} lines]"

        expanded = repl.expand_pastes(session, f"explain this: {marker}")

    assert body in expanded
    assert marker not in expanded
    assert session.loca.pastes == []  # consumed, so the next turn starts clean


def test_expand_pastes_is_a_no_op_without_pastes(make_agent):
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    agent = make_agent()
    with create_pipe_input() as pipe:
        session = repl.build_session(agent, _console(), input=pipe, output=DummyOutput())

        assert repl.expand_pastes(session, "plain text") == "plain text"
    assert repl.expand_pastes(None, "plain text") == "plain text"


def _completions(agent, text):
    from prompt_toolkit.document import Document
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with create_pipe_input() as pipe:
        session = repl.build_session(agent, _console(), input=pipe, output=DummyOutput())
        completer = session.completer
        return [c.text for c in completer.get_completions(Document(text, len(text)), None)]


def test_at_mentions_complete_workspace_paths(make_agent, tmp_path):
    (tmp_path / "loader.py").write_text("x = 1\n")
    (tmp_path / "loadtest.txt").write_text("y\n")
    (tmp_path / "src").mkdir()
    (tmp_path / ".git").mkdir()
    agent = make_agent()

    assert sorted(_completions(agent, "look at @load")) == ["loader.py", "loadtest.txt"]
    assert "src/" in _completions(agent, "check @s")  # directories end with / to chain
    assert _completions(agent, "@.gi") == []  # .git is never worth suggesting


def test_at_mentions_complete_inside_a_directory(make_agent, tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "main.py").write_text("x\n")
    agent = make_agent()

    assert "pkg/main.py" in _completions(agent, "@pkg/ma")


def test_slash_completion_still_works(make_agent):
    assert "help" in _completions(make_agent(), "/hel")


def test_noise_directories_are_not_offered(make_agent, tmp_path):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "notes.md").write_text("x\n")
    agent = make_agent()

    completions = _completions(agent, "@no")

    assert "notes.md" in completions
    assert "node_modules/" not in completions
