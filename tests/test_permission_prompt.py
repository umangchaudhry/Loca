"""Answering a permission prompt has to mean something.

"Always allow" (the old `a` answer) was a no-op in the default ask mode: it recorded a
binary in a set that only allowlist mode consulted, and file writes had no "always"
option at all — so the same question came back every turn until the user stopped
reading it. Denials were equally lossy: the model got a bare "Denied by user." and
usually retried the same thing.
"""

import io
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from rich.console import Console

import localagent.repl as repl
from localagent.config import Config
from localagent.permissions import PermissionManager
from localagent import settings


@pytest.fixture
def perms(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(repl, "suspend_interrupt", nullcontext)
    monkeypatch.setattr(settings, "GLOBAL_SETTINGS", tmp_path / "home" / "settings.toml")
    console = Console(file=io.StringIO(), force_terminal=False, width=200)
    return PermissionManager(Config(workspace=str(tmp_path)), console, tmp_path)


def _answers(monkeypatch, *labels):
    """Drive repl.select by option label, in order."""
    queue = list(labels)
    picked = []

    def fake_select(_console, _title, options):
        want = queue.pop(0)
        index = next(i for i, o in enumerate(options) if want.lower() in o.lower())
        picked.append(options[index])
        return index

    monkeypatch.setattr(repl, "select", fake_select)
    return picked


def test_yes_allows_once_and_asks_again(perms, monkeypatch):
    _answers(monkeypatch, "Yes — allow once", "Yes — allow once")

    assert perms.gate_shell("touch a")[0] is True
    assert perms.gate_shell("touch b")[0] is True  # asked again, not remembered


def test_always_allow_for_the_session_stops_asking(perms, monkeypatch, tmp_path):
    _answers(monkeypatch, "always allow", "This session only")

    assert perms.gate_shell("npm run build")[0] is True
    # No prompt this time: repl.select would raise IndexError if it were consulted.
    assert perms.gate_shell("npm run test")[0] is True
    assert not (tmp_path / ".loca" / "settings.toml").exists()  # session scope writes nothing


def test_always_allow_for_the_project_persists_to_settings(perms, monkeypatch, tmp_path):
    _answers(monkeypatch, "always allow", "This project")

    assert perms.gate_shell("pytest -q tests/test_x.py")[0] is True

    saved = (tmp_path / ".loca" / "settings.toml").read_text()
    assert "[permissions]" in saved
    # A flag is not a subcommand, so the rule scopes to the binary.
    assert "run_shell(pytest*)" in saved
    # A fresh manager in the same workspace inherits the decision.
    fresh = PermissionManager(Config(workspace=str(tmp_path)), perms.console, tmp_path)
    assert fresh.gate_shell("pytest -q other_test.py")[0] is True


def test_the_persisted_rule_is_scoped_to_the_subcommand(perms, monkeypatch, tmp_path):
    """Approving `git status` must not also approve `git push`."""
    _answers(monkeypatch, "always allow", "This project")
    perms.gate_shell("git commit -m wip")

    saved = (tmp_path / ".loca" / "settings.toml").read_text()
    assert "run_shell(git commit*)" in saved
    assert "run_shell(git*)" not in saved


def test_a_denial_can_carry_an_instruction_for_the_model(perms, monkeypatch):
    _answers(monkeypatch, "tell Loca what to do instead")
    monkeypatch.setattr(
        "localagent.permissions.Prompt.ask", lambda *a, **k: "use make build instead"
    )

    ok, reason = perms.gate_shell("npm run build")

    assert ok is False
    assert "use make build instead" in reason


def test_a_plain_no_still_denies_without_asking_for_feedback(perms, monkeypatch):
    _answers(monkeypatch, "No")

    ok, reason = perms.gate_shell("rm -rf build")

    assert ok is False and reason == "Denied by user."


def test_always_allow_on_a_file_write_covers_the_directory(perms, monkeypatch, tmp_path):
    _answers(monkeypatch, "always allow", "This project")
    target = tmp_path / "src" / "app.py"
    target.parent.mkdir()

    assert perms.gate_path("write_file", target, "Overwrite app.py")[0] is True

    saved = (tmp_path / ".loca" / "settings.toml").read_text()
    assert "write_file(" in saved and "src/*" in saved
    # A sibling file in the same directory no longer prompts.
    assert perms.gate_path("write_file", target.parent / "other.py", "Create other.py")[0] is True


def test_dismissing_the_menu_denies(perms, monkeypatch):
    monkeypatch.setattr(repl, "select", lambda *a, **k: None)

    assert perms.gate_shell("rm -rf x")[0] is False


# --- settings file handling ---------------------------------------------------

def test_global_and_project_rules_are_merged(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "GLOBAL_SETTINGS", tmp_path / "global-settings.toml")
    settings.append_rule("deny", "run_shell(git push*)", scope="global", workspace=tmp_path)
    settings.append_rule("allow", "run_shell(ls*)", scope="project", workspace=tmp_path)

    rules = settings.load_permission_rules(tmp_path)

    assert rules["deny"] == ["run_shell(git push*)"]
    assert rules["allow"] == ["run_shell(ls*)"]


def test_appending_preserves_the_other_buckets(tmp_path):
    settings.append_rule("deny", "run_shell(git push*)", scope="project", workspace=tmp_path)
    settings.append_rule("allow", "run_shell(pytest*)", scope="project", workspace=tmp_path)

    rules = settings.load_permission_rules(tmp_path)

    assert rules["deny"] == ["run_shell(git push*)"]
    assert rules["allow"] == ["run_shell(pytest*)"]


def test_a_broken_settings_file_does_not_stop_startup(tmp_path):
    path = tmp_path / ".loca" / "settings.toml"
    path.parent.mkdir()
    path.write_text("this is not [ valid toml")

    assert settings.load_permission_rules(tmp_path) == {"allow": [], "deny": [], "ask": []}


def test_rules_with_quotes_survive_a_round_trip(tmp_path):
    rule = 'run_shell(echo "hi"*)'
    settings.append_rule("allow", rule, scope="project", workspace=tmp_path)

    assert settings.load_permission_rules(tmp_path)["allow"] == [rule]


def test_unparseable_rules_are_reported_not_swallowed(tmp_path):
    from localagent.permissions import PermissionRules

    rules = PermissionRules(allow=["run_shell(ls*)", "!!! nonsense"], deny=[], ask=[])

    assert rules.invalid == ["!!! nonsense"]
    assert rules.evaluate("run_shell", "ls -la") == "allow"
