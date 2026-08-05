"""Gaps in the permission layer around file paths.

* `delete_path` documented itself as "always gated by permission" but deleted silently
  in auto and allowlist modes.
* `move_path` gated only the destination — a move is a delete for the source, so a file
  could be moved out of the workspace unprompted, and moved onto a never-read path,
  laundering away the read-before-edit guard.
* Read tools ignored the documented deny/ask rules and `restrict_to_workspace` entirely.
"""

import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _no_tty(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))


def test_delete_always_prompts_even_in_auto_mode(make_agent, tmp_path):
    victim = tmp_path / "important.py"
    victim.write_text("work\n")
    reg = make_agent(permission_mode="auto").registry

    out = reg.execute("delete_path", {"path": "important.py"})

    assert "Denied" in out  # prompt -> auto-denied without a tty
    assert victim.exists()


def test_an_explicit_allow_rule_still_permits_deletion(make_agent, tmp_path):
    (tmp_path / "junk.tmp").write_text("x")
    reg = make_agent(permission_mode="auto", allow_rules=["delete_path(*.tmp)"]).registry

    out = reg.execute("delete_path", {"path": "junk.tmp"})

    assert "Deleted" in out
    assert not (tmp_path / "junk.tmp").exists()


def test_moving_a_file_out_of_the_workspace_is_gated(make_agent, tmp_path):
    inside = tmp_path / "secret.py"
    inside.write_text("data\n")
    reg = make_agent(permission_mode="allowlist").registry

    out = reg.execute("move_path", {"src": "secret.py", "dst": str(tmp_path.parent / "leaked.py")})

    assert "Denied" in out
    assert inside.exists()
    assert not (tmp_path.parent / "leaked.py").exists()


def test_a_move_carries_the_read_before_edit_state(make_agent, tmp_path):
    """Moving onto a fresh path used to reset the guard: the destination counted as
    never-read, and the source stayed "seen" forever."""
    src = tmp_path / "a.py"
    src.write_text("v = 1\n")
    agent = make_agent(permission_mode="auto")
    reg = agent.registry
    reg.execute("read_file", {"path": "a.py"})

    assert "Moved" in reg.execute("move_path", {"src": "a.py", "dst": "b.py"})

    # The destination inherits the read: an overwrite is grounded.
    assert "Wrote" in reg.execute("write_file", {"path": "b.py", "content": "v = 2\n"})
    # And the old path is forgotten (a new file created there is not pre-approved).
    (tmp_path / "a.py").write_text("someone else's content\n")
    assert "Blocked" in reg.execute("write_file", {"path": "a.py", "content": "v = 3\n"})


def test_read_tools_honor_deny_rules(make_agent, tmp_path):
    (tmp_path / ".env").write_text("SECRET=1\n")
    reg = make_agent(permission_mode="auto", deny_rules=["read_file(*.env)"]).registry

    out = reg.execute("read_file", {"path": ".env"})

    assert "deny rule" in out
    assert "SECRET" not in out


def test_reading_outside_the_workspace_is_gated_and_cached(make_agent, tmp_path, monkeypatch):
    outside = tmp_path.parent / "outside-loca-test.txt"
    outside.write_text("external\n")
    agent = make_agent(permission_mode="auto")
    prompts = []

    def fake_prompt(message, command=None):
        prompts.append(message)
        return True

    monkeypatch.setattr(agent.permissions, "_prompt", fake_prompt)
    try:
        first = agent.registry.execute("read_file", {"path": str(outside)})
        sibling = tmp_path.parent / "outside-loca-test-2.txt"
        sibling.write_text("also external\n")
        second = agent.registry.execute("read_file", {"path": str(sibling)})
    finally:
        outside.unlink(missing_ok=True)
        (tmp_path.parent / "outside-loca-test-2.txt").unlink(missing_ok=True)

    assert "external" in first and "also external" in second
    # One approval covers the directory — no prompt fatigue for a project's sibling files.
    assert len(prompts) == 1


def test_reads_inside_the_workspace_are_never_gated(make_agent, tmp_path, monkeypatch):
    (tmp_path / "code.py").write_text("v = 1\n")
    agent = make_agent(permission_mode="ask")
    monkeypatch.setattr(
        agent.permissions, "_prompt",
        lambda *a, **k: pytest.fail("a workspace read must never prompt"),
    )

    assert "v = 1" in agent.registry.execute("read_file", {"path": "code.py"})
    assert "code.py" in agent.registry.execute("glob", {"pattern": "*.py"})
    assert "v = 1" in agent.registry.execute("grep", {"pattern": "v ="})
    assert "code.py" in agent.registry.execute("list_dir", {})


def test_glob_and_grep_honor_deny_rules(make_agent, tmp_path):
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "keys.txt").write_text("AKIA-EXAMPLE\n")
    reg = make_agent(
        permission_mode="auto", deny_rules=["grep(*secrets*)", "glob(*secrets*)"]
    ).registry

    assert "deny rule" in reg.execute("grep", {"pattern": "AKIA", "path": "secrets"})
    assert "deny rule" in reg.execute("glob", {"pattern": "*", "path": "secrets"})


# --- MCP-style tool gating ---------------------------------------------------

def test_gate_tool_prompts_in_ask_mode_and_allows_read_only(make_agent):
    perms = make_agent(permission_mode="ask").permissions

    assert perms.gate_tool("mcp__tracker__create_issue", '{"title": "x"}')[0] is False
    assert perms.gate_tool("mcp__tracker__list_issues", "{}", read_only=True)[0] is True


def test_glob_rules_can_cover_a_whole_mcp_server(make_agent):
    perms = make_agent(permission_mode="auto", deny_rules=["mcp__deploy__*"]).permissions

    assert perms.gate_tool("mcp__deploy__ship_it", "{}")[0] is False
    assert perms.gate_tool("mcp__tracker__list", "{}")[0] is True


def test_rule_names_with_digits_and_underscores_parse(make_agent):
    """The old rule pattern silently dropped these, so the rule never applied."""
    perms = make_agent(permission_mode="auto", deny_rules=["mcp__github2__create_pr"]).permissions

    assert perms.gate_tool("mcp__github2__create_pr", "{}")[0] is False
