"""Plan mode's promise is that nothing can change while the user reviews a plan.

That promise was false: `sed -i`, `find -delete` and `env rm` were classified read-only,
a newline smuggled a second command past the classifier, and a sub-agent could call
present_plan to switch plan mode off for the whole session. This file sweeps every
mutating tool and asserts the filesystem is untouched.
"""

import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _no_tty(monkeypatch):
    """Non-interactive: any permission prompt deterministically auto-denies, so a test
    failure means the guard let something through, not that a prompt appeared."""
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))


@pytest.fixture
def planning(make_agent, tmp_path):
    agent = make_agent(plan_mode=True, permission_mode="auto")
    (tmp_path / "target.py").write_text("original\n")
    (tmp_path / "dir").mkdir()
    agent.registry.ctx.mark_seen(tmp_path / "target.py")  # not the guard under test
    return agent


def _files(tmp_path):
    return {p.name: p.read_text() for p in tmp_path.iterdir() if p.is_file()}


@pytest.mark.parametrize("tool, args", [
    ("write_file", {"path": "target.py", "content": "REPLACED"}),
    ("write_file", {"path": "new.py", "content": "NEW"}),
    ("write_file", {"path": "target.py", "content": "MORE", "append": True}),
    ("edit_file", {"path": "target.py", "old_string": "original", "new_string": "changed"}),
    ("make_dir", {"path": "fresh"}),
    ("move_path", {"src": "target.py", "dst": "moved.py"}),
    ("delete_path", {"path": "target.py"}),
])
def test_mutating_file_tools_are_blocked(planning, tmp_path, tool, args):
    before = _files(tmp_path)

    out = planning.registry.execute(tool, args)

    assert "Blocked" in out and "plan mode" in out.lower()
    assert _files(tmp_path) == before
    assert not (tmp_path / "fresh").exists()
    assert not (tmp_path / "moved.py").exists()


def test_notebook_edits_are_blocked(planning, tmp_path):
    nb = tmp_path / "nb.ipynb"
    nb.write_text('{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}')

    out = planning.registry.execute(
        "edit_notebook", {"path": "nb.ipynb", "cell": 0, "source": "x = 1"}
    )

    assert "Blocked" in out
    assert '"cells": []' in nb.read_text()


@pytest.mark.parametrize("command", [
    "touch created.txt",
    "rm -f target.py",
    "sed -i '' s/original/changed/ target.py",
    "awk '{print > \"target.py\"}' target.py",
    "env rm -f target.py",
    "FOO=1 rm -f target.py",
    "find . -name 'target.py' -delete",
    "find . -exec rm {} +",
    "ls -la\nrm -f target.py",
    "git init && git commit --allow-empty -m x",
    "sort -o target.py target.py",
    "git branch -D main",
])
def test_state_changing_shell_is_blocked(planning, tmp_path, command):
    before = _files(tmp_path)

    out = planning.registry.execute("run_shell", {"command": command})

    assert "Blocked" in out, f"plan mode allowed: {command}"
    assert _files(tmp_path) == before
    assert not (tmp_path / "created.txt").exists()


def test_background_shell_is_blocked_too(planning, tmp_path):
    out = planning.registry.execute("run_background", {"command": "touch bg.txt"})

    assert "Blocked" in out
    assert not (tmp_path / "bg.txt").exists()


@pytest.mark.parametrize("command", ["ls -la", "cat target.py", "git status", "wc -l target.py"])
def test_read_only_shell_still_runs_while_planning(planning, command):
    out = planning.registry.execute("run_shell", {"command": command})

    assert "Blocked" not in out


def test_reads_and_searches_still_work_while_planning(planning):
    assert "original" in planning.registry.execute("read_file", {"path": "target.py"})
    assert "target.py" in planning.registry.execute("glob", {"pattern": "*.py"})
    assert "original" in planning.registry.execute("grep", {"pattern": "original"})
    assert "target.py" in planning.registry.execute("list_dir", {})


# --- a sub-agent cannot unlock the session ----------------------------------

def _msg(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None,
                           finish_reason=None, usage=None)


def _tc(name, arguments, call_id="c1"):
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=arguments))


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


def test_a_subagent_cannot_present_a_plan_and_unlock_plan_mode(planning):
    tier = planning.models.default_tier()
    planning.models._clients[tier] = Scripted([
        _msg(tool_calls=[_tc("present_plan", '{"plan": "1. do it"}')]),
        _msg(content="sub done"),
    ])

    result = planning.run_subagent("investigate the parser")

    assert planning.plan_mode is True  # still locked
    assert planning.permissions.plan_mode is True
    assert "only the main agent" in str(result) or "sub done" in str(result)


def test_a_subagent_cannot_change_the_model_or_effort(planning):
    tier = planning.models.default_tier()
    before = planning.config.effort
    planning.models._clients[tier] = Scripted([
        _msg(tool_calls=[_tc("set_model", '{"effort": "max"}')]),
        _msg(content="sub done"),
    ])

    planning.run_subagent("do a small thing")

    assert planning.config.effort == before


def test_a_subagent_cannot_overwrite_the_main_checklist(planning):
    tier = planning.models.default_tier()
    planning.todos = [{"content": "main plan item", "status": "in_progress"}]
    planning.models._clients[tier] = Scripted([
        _msg(tool_calls=[_tc("update_todos", '{"todos": [{"content": "mine", "status": "pending"}]}')]),
        _msg(content="sub done"),
    ])

    planning.run_subagent("do a small thing")

    assert planning.todos == [{"content": "main plan item", "status": "in_progress"}]


def test_set_model_effort_alone_now_applies(make_agent):
    """Same bug from the other side: asking to change only the effort reported state."""
    from localagent.tools import agents as agent_tools

    agent = make_agent()

    out = agent_tools._set_model({"effort": "low"}, agent.registry.ctx)

    assert agent.config.effort == "low"
    assert "effort=low" in out
