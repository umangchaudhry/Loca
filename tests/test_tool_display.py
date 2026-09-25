"""What the user sees while the model works.

Two gaps: tool arguments were dumped as a generic key=value list, so the one thing that
matters (which file? which command?) was buried behind whatever the model sent first;
and tool RESULTS were never shown at all — the user saw every invocation but no
outcome, which is most of what deciding to interrupt early depends on.
"""

import io
import json
from types import SimpleNamespace

from rich.console import Console

from localagent.agent import _result_summary, _tool_args


def test_read_file_shows_the_path_and_range():
    assert _tool_args("read_file", {"path": "app/main.py"}) == "app/main.py"
    assert _tool_args(
        "read_file", {"path": "a.py", "start_line": 10, "end_line": 40}
    ) == "a.py:10-40"


def test_write_and_edit_show_the_path_and_size():
    assert _tool_args("write_file", {"path": "x.py", "content": "abc"}) == "x.py (+3 chars)"
    assert "append" in _tool_args(
        "write_file", {"path": "log.txt", "content": "a", "append": True}
    )
    assert _tool_args("edit_file", {"path": "x.py", "old_string": "a", "new_string": "b"}) == "x.py"


def test_shell_shows_the_command_with_newlines_made_visible():
    assert _tool_args("run_shell", {"command": "pytest -q"}) == "pytest -q"
    assert "↵" in _tool_args("run_shell", {"command": "ls\nrm x"})
    long = _tool_args("run_shell", {"command": "x" * 200})
    assert len(long) <= 101 and long.endswith("…")


def test_search_shows_the_pattern_and_scope():
    assert _tool_args("grep", {"pattern": "choose_tier", "path": "localagent"}) == (
        "'choose_tier' in localagent"
    )
    assert _tool_args("glob", {"pattern": "**/*.py"}) == "'**/*.py'"


def test_move_and_agents_read_naturally():
    assert _tool_args("move_path", {"src": "a.py", "dst": "b.py"}) == "a.py → b.py"
    assert _tool_args("spawn_agents", {"tasks": [{"task": "x"}, {"task": "y"}]}) == "2 task(s)"
    assert _tool_args("spawn_agent", {"agent": "explore", "task": "find the loop"}) == (
        "explore: find the loop"
    )


def test_unknown_tools_fall_back_to_the_generic_rendering():
    out = _tool_args("mcp__tracker__create", {"title": "bug", "priority": 2})

    assert "title=bug" in out and "priority=2" in out


# --- result summaries --------------------------------------------------------

def test_a_shell_result_summarizes_exit_code_and_size():
    result = "$ pytest -q\n(exit code: 0)\n--- stdout ---\nline1\nline2\nline3"

    summary = _result_summary(result)

    assert "exit 0" in summary and "3 line(s)" in summary


def test_a_failing_command_shows_its_exit_code():
    assert "exit 1" in _result_summary("$ ruff check .\n(exit code: 1)\n--- stdout ---\nE501")


def test_errors_lead_with_the_error():
    assert _result_summary("Error: no such file: x.py").startswith("Error: no such file")
    assert _result_summary("Blocked: plan mode is read-only.").startswith("Blocked")


def test_multi_line_output_is_counted_not_dumped():
    summary = _result_summary("\n".join(f"line {i}" for i in range(50)))

    assert summary.startswith("50 line(s)")
    assert len(summary) < 200


def test_empty_output_says_so():
    assert _result_summary("") == "(no output)"
    assert _result_summary("   \n ") == "(no output)"


# --- end to end in the loop --------------------------------------------------

def _msg(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None,
                           finish_reason=None, usage=None)


def _tc(name, args):
    return SimpleNamespace(id="c1", type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class Scripted:
    max_tokens = 8192

    def __init__(self, scripted):
        self.scripted = scripted
        self.i = 0

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        msg = self.scripted[min(self.i, len(self.scripted) - 1)]
        self.i += 1
        return msg


def test_the_turn_prints_both_the_call_and_its_outcome(make_agent, tmp_path):
    (tmp_path / "data.txt").write_text("alpha\nbeta\n")
    agent = make_agent()
    agent.console = Console(file=io.StringIO(), force_terminal=False, width=120)
    tier = agent.models.default_tier()
    agent.models._clients[tier] = Scripted([
        _msg(tool_calls=[_tc("read_file", {"path": "data.txt"})]),
        _msg(content="It says alpha and beta."),
    ])

    agent.run_turn("read data.txt")

    out = agent.console.file.getvalue()
    assert "→ read_file(data.txt)" in out
    assert "⎿" in out and "line(s)" in out
