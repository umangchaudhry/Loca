"""Sub-agent cancellation, result integrity, and process hygiene.

Esc could not stop a fan-out: the async exception went only to the thread running the
turn, which was blocked in ThreadPoolExecutor.__exit__ waiting for every worker — and
after exit killed the model servers, those workers ground through connection-refused
retries (the Ctrl-C-hangs-on-exit report). Meanwhile one failing sub-agent threw away
every other agent's completed work, and a step-exhausted or empty agent reported
partial work to the parent as though it were finished.
"""

import json
import os
import signal
import threading
import time
from types import SimpleNamespace

import pytest

from localagent.agent import AgentRunner


def _msg(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None,
                           finish_reason=None, usage=None)


def _tc(name, args, call_id="c1"):
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class Looping:
    """Always asks for another tool call, so the runner only stops when told to."""

    max_tokens = 8192

    def __init__(self, delay=0.0):
        self.calls = 0
        self.delay = delay

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)  # stand in for a real generation
        return _msg(tool_calls=[_tc("list_dir", {}, f"c{self.calls}")])


class Answering:
    max_tokens = 8192

    def __init__(self, answer="sub result"):
        self.answer = answer

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        return _msg(content=self.answer)


def _sub(agent, **kw):
    return AgentRunner(agent, tier=agent.models.default_tier(), system="s",
                       label="sub:x", depth=1, **kw)


# --- cancellation ------------------------------------------------------------

def test_a_cancelled_subagent_returns_its_partial_work(make_agent):
    agent = make_agent(subagent_max_steps=100)
    agent.models._clients[agent.models.default_tier()] = Looping(delay=0.02)
    runner = _sub(agent)

    def cancel_once_there_is_work_to_lose():
        # Cancelling after a fixed sleep raced the sub-agent's first tool call:
        # on a loaded CI runner the wait elapsed before list_dir had been
        # recorded, and the assertion below then read as "partial work was
        # thrown away" when in truth there was not yet any work. Wait for the
        # work to exist, which is the precondition the test is really about.
        deadline = time.monotonic() + 10
        while not runner.activity and time.monotonic() < deadline:
            time.sleep(0.005)
        agent.cancel.set()

    threading.Thread(target=cancel_once_there_is_work_to_lose, daemon=True).start()
    result = runner.run("keep going")

    assert result.startswith("[cancelled by the user]")
    assert "list_dir" in result  # what it managed to do is reported, not thrown away


def test_cancelling_mid_step_still_answers_every_tool_call(make_agent):
    """A tool_calls message with an unanswered id makes the whole window unusable."""
    from tests.test_transcript import assert_transcript_valid

    agent = make_agent(subagent_max_steps=100)
    agent.models._clients[agent.models.default_tier()] = Looping(delay=0.02)
    runner = _sub(agent)
    threading.Thread(
        target=lambda: (time.sleep(0.05), agent.cancel.set()), daemon=True
    ).start()

    runner.run("keep going")

    assert_transcript_valid(runner.messages)


def test_a_parallel_fan_out_stops_promptly_when_cancelled(make_agent):
    agent = make_agent(subagent_max_steps=100, max_parallel_agents=3)
    agent.models._clients[agent.models.default_tier()] = Looping(delay=0.05)
    threading.Thread(
        target=lambda: (time.sleep(0.1), agent.cancel.set()), daemon=True
    ).start()

    started = time.monotonic()
    result = agent.run_subagents([{"task": f"task {i}"} for i in range(3)])
    elapsed = time.monotonic() - started

    assert elapsed < 20, "cancelling a fan-out should not wait out every worker"
    assert result.count("[cancelled") >= 1


def test_the_cancel_flag_is_cleared_for_the_next_turn(make_agent):
    agent = make_agent()
    agent.models._clients[agent.models.default_tier()] = Answering()
    agent.cancel.set()

    assert agent.run_turn("still works?") == "sub result"
    assert not agent.cancel.is_set()


# --- result integrity --------------------------------------------------------

def test_one_failing_subagent_does_not_discard_the_others(make_agent):
    agent = make_agent(max_parallel_agents=3)

    original = agent._run_one

    # Keyed by TASK, not by call order: workers run concurrently, so which task is
    # served second is up to the scheduler (this test failed on 3.13 and passed on
    # 3.12 for exactly that reason).
    def flaky(task, tier, context, depth, tag, agent_name=None, **kw):
        if task == "beta":
            raise RuntimeError("this worker exploded")
        return f"result for {task}"

    agent._run_one = lambda task, tier, context, depth, tag, agent=None: flaky(
        task, tier, context, depth, tag, agent
    )
    try:
        result = agent.run_subagents([{"task": "alpha"}, {"task": "beta"}, {"task": "gamma"}])
    finally:
        agent._run_one = original

    assert "result for alpha" in result  # a sibling's work survives
    assert "result for gamma" in result
    assert "[error]" in result and "exploded" in result  # and the failure is reported


def test_a_step_exhausted_subagent_is_labelled_incomplete(make_agent):
    agent = make_agent(subagent_max_steps=2)
    agent.models._clients[agent.models.default_tier()] = Looping()

    result = _sub(agent).run("do something endless")

    assert "[incomplete: this turn reached its" in result and "step limit" in result
    assert "list_dir" in result  # with the activity it managed


def test_an_empty_subagent_report_is_replaced_by_its_activity(make_agent):
    agent = make_agent()

    class Silent:
        max_tokens = 8192

        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
                 max_tokens=None, on_progress=None):
            self.calls += 1
            if self.calls == 1:
                return _msg(tool_calls=[_tc("list_dir", {})])
            return _msg(content="   ")  # whitespace only

    agent.models._clients[agent.models.default_tier()] = Silent()

    result = agent.run_subagent("look around")

    assert "[no answer produced]" in result
    assert "list_dir" in result  # what it did is reported instead of silence


def test_a_subagent_report_is_capped_before_it_enters_the_parent_context(make_agent):
    agent = make_agent(subagent_result_chars=500)
    agent.models._clients[agent.models.default_tier()] = Answering("x" * 5000)

    result = agent.run_subagent("write a lot")

    assert len(result) < 1200
    assert "truncated" in result


def test_the_done_line_reports_steps_and_elapsed_time(make_agent):
    agent = make_agent()
    agent.models._clients[agent.models.default_tier()] = Answering()

    agent.run_subagent("quick task")

    out = agent.console.file.getvalue()
    assert "done" in out and "steps" in out


# --- process hygiene ---------------------------------------------------------

@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_killing_a_background_job_kills_its_children(make_agent):
    """`npm run dev` is a shell that spawns node: killing the shell alone left the real
    process running and its port bound after Loca exited."""
    agent = make_agent()
    job = agent.background.start("sh -c 'sleep 30 & echo started; wait'")
    deadline = time.time() + 5
    while time.time() < deadline and "started" not in job.new_output():
        time.sleep(0.05)
    group = os.getpgid(job.proc.pid)

    job.kill()

    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            os.killpg(group, 0)
        except (ProcessLookupError, PermissionError):
            return  # the whole group is gone
        time.sleep(0.05)
    pytest.fail("the process group survived kill()")


def test_background_output_is_bounded(make_agent):
    from localagent import background

    agent = make_agent()
    job = agent.background.start("seq 1 5000")
    deadline = time.time() + 10
    while time.time() < deadline and job.exit_code is None:
        time.sleep(0.05)

    out = job.new_output()

    assert out.count("\n") <= background.MAX_LINES + 2
    assert "dropped" in out  # and it says what it dropped


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_a_timed_out_shell_command_reports_output_and_kills_the_tree(make_agent):
    agent = make_agent()

    out = agent.registry.execute(
        "run_shell", {"command": "echo before-timeout; sleep 30", "timeout": 1}
    )

    assert "timed out" in out
    assert "before-timeout" in out  # the output it had produced is not discarded
    assert "run_background" in out  # and it says what to do instead


def test_an_interactive_command_cannot_steal_the_users_keystrokes(make_agent):
    """stdin is /dev/null: a command waiting for input fails fast instead of hanging
    for the full timeout while eating what the user types."""
    out = make_agent().registry.execute(
        "run_shell", {"command": "read -r line && echo \"got $line\"", "timeout": 5}
    )

    assert "(exit code: 1)" in out  # `read` failed on /dev/null instead of waiting
    assert "got hello" not in out


def test_signal_handling_helper_is_tolerant_of_a_dead_process():
    from localagent.background import kill_tree

    proc = SimpleNamespace(pid=999999, poll=lambda: None, returncode=None,
                           terminate=lambda: None, kill=lambda: None,
                           wait=lambda timeout=None: 0)
    kill_tree(proc)  # must not raise even though the pid does not exist


def test_popen_kwargs_isolate_the_process_group_on_posix():
    from localagent.background import popen_kwargs

    kwargs = popen_kwargs()

    if os.name == "posix":
        assert kwargs == {"start_new_session": True}
    else:
        assert kwargs == {}


def test_signal_module_is_used_for_group_termination():
    """Guards the mechanism: terminating only proc would leave orphans."""
    import inspect

    from localagent import background

    source = inspect.getsource(background.kill_tree)
    assert "killpg" in source and "SIGKILL" in source
    assert signal.SIGTERM  # sanity
