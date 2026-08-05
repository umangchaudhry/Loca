import io
import sys
from types import SimpleNamespace

import pytest
from rich.console import Console

from localagent.config import Config
from localagent.permissions import PermissionManager


@pytest.fixture(autouse=True)
def _no_tty(monkeypatch):
    # Force non-interactive so any approval prompt deterministically auto-denies.
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))


def mgr(tmp_path, **kw):
    cfg = Config(workspace=str(tmp_path), **kw)
    return PermissionManager(cfg, Console(file=io.StringIO()), tmp_path)


def test_auto_mode_allows(tmp_path):
    assert mgr(tmp_path, permission_mode="auto").gate_shell("rm -rf x")[0] is True


def test_ask_mode_denies_a_mutating_command_without_tty(tmp_path):
    assert mgr(tmp_path, permission_mode="ask").gate_shell("touch x")[0] is False


def test_ask_mode_runs_read_only_commands_without_prompting(tmp_path):
    """Claude Code parity, and the reason it matters: prompting for `ls` and
    `git status` trains people to approve without reading."""
    m = mgr(tmp_path, permission_mode="ask")
    assert m.gate_shell("ls -la")[0] is True
    assert m.gate_shell("git status")[0] is True
    assert m.gate_shell("grep -rn TODO .")[0] is True
    assert m.gate_shell("rm -rf build")[0] is False


def test_an_ask_rule_still_prompts_for_a_read_only_command(tmp_path):
    m = mgr(tmp_path, permission_mode="ask", ask_rules=["run_shell(git *)"])
    assert m.gate_shell("git status")[0] is False  # prompt -> auto-denied, no tty


def test_allowlist_runs_allowlisted_only(tmp_path):
    m = mgr(tmp_path, permission_mode="allowlist")
    assert m.gate_shell("ls -la")[0] is True
    assert m.gate_shell("frobnicate --now")[0] is False  # not allowlisted -> prompt -> deny


def test_allowlist_blocks_chaining(tmp_path):
    assert mgr(tmp_path, permission_mode="allowlist").gate_shell("ls; rm -rf /")[0] is False


def test_deny_rule_overrides_mode(tmp_path):
    m = mgr(tmp_path, permission_mode="auto", deny_rules=["run_shell(git push*)"])
    ok, reason = m.gate_shell("git push origin main")
    assert ok is False and "deny" in (reason or "").lower()


def test_allow_rule_overrides_ask(tmp_path):
    m = mgr(tmp_path, permission_mode="ask", allow_rules=["run_shell(ls*)"])
    assert m.gate_shell("ls -la")[0] is True


def test_deny_beats_allow(tmp_path):
    m = mgr(tmp_path, permission_mode="auto",
            allow_rules=["run_shell(git*)"], deny_rules=["run_shell(git push*)"])
    assert m.gate_shell("git push")[0] is False
    assert m.gate_shell("git status")[0] is True


def test_read_only_classifier(tmp_path):
    m = mgr(tmp_path)
    assert m.is_read_only("ls -la")
    assert m.is_read_only("git status")
    assert not m.is_read_only("git push")
    assert not m.is_read_only("rm x")
    assert not m.is_read_only("cat a | sh")  # shell chaining is never read-only


def test_a_newline_cannot_smuggle_a_second_command(tmp_path):
    """`sh -c` runs this as two commands; the classifier used to see only `ls`, so it
    passed both plan mode and the allowlist."""
    m = mgr(tmp_path, permission_mode="allowlist")
    assert not m.is_read_only("ls -la\nrm -rf build")
    assert not m.is_read_only("git status\r\ngit push")
    assert m.gate_shell("ls -la\nrm -rf build")[0] is False


@pytest.mark.parametrize("command", [
    "sed -i '' s/a/b/g app.py",       # edits in place
    "sed -n 1,5p app.py",             # unclassifiable by flags: sed is out entirely
    "awk '{print > \"out.txt\"}' in.txt",
    "env rm -rf build",               # env execs anything
    "FOO=bar rm -rf build",           # inline assignment hides the binary
    "find . -delete",
    "find . -exec rm {} +",
    "sort -o sorted.txt in.txt",      # -o writes a file
    "git branch -D main",             # deletes a branch
    "git tag -d v1",
    "git remote add evil https://x",
    "git -c core.pager=!sh log",      # global option can execute code
])
def test_mutating_commands_are_not_read_only(tmp_path, command):
    assert not mgr(tmp_path).is_read_only(command)


@pytest.mark.parametrize("command", [
    "find . -name '*-delete*'",       # a pattern, not the -delete action
    "find . -type f -name '*.py'",
    "sort names.txt",
    "git rev-parse --abbrev-ref HEAD",
    "git log --oneline -20",
    "ps aux",
    "diff a.py b.py",
])
def test_genuinely_read_only_commands_still_pass(tmp_path, command):
    assert mgr(tmp_path).is_read_only(command)


def test_the_allowlist_is_documented_as_code_execution_not_read_only(tmp_path):
    """It contains python/pip/npm/cargo/git — anything but read-only. The read-only
    set lives in permissions.py and needs no allowlist entry."""
    from localagent.config import DEFAULT_ALLOWLIST

    assert "env" not in DEFAULT_ALLOWLIST
    assert "ls" not in DEFAULT_ALLOWLIST  # classified, not allowlisted
    assert {"python", "npm", "git"} <= set(DEFAULT_ALLOWLIST)


def test_workspace_sandbox(tmp_path):
    m = mgr(tmp_path, permission_mode="auto")
    assert m.gate_path("write_file", tmp_path / "inside.txt", "write")[0] is True
    assert m.gate_path("write_file", tmp_path.parent / "outside.txt", "write")[0] is False


def test_prompt_shows_untrusted_text_literally(tmp_path, monkeypatch):
    """Rich markup must not eat a bracket glob in the command, nor the menu labels
    (regression: the old [y]/[n]/[a] hint rendered as "es / o / lways allow")."""
    from contextlib import nullcontext

    import localagent.repl as repl

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(repl, "suspend_interrupt", nullcontext)

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=200)
    m = PermissionManager(Config(workspace=str(tmp_path)), console, tmp_path)

    shown = {}

    def fake_select(_console, title, options):
        shown["title"] = title
        shown["options"] = options
        return options.index("No")

    monkeypatch.setattr(repl, "select", fake_select)
    ok, reason = m.gate_shell('rm -f "*.py[co]"')

    assert ok is False
    assert '"*.py[co]"' in buf.getvalue()  # the command survived markup rendering
    assert any("always allow" in o for o in shown["options"])
