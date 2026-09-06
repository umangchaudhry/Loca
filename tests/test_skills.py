"""The skills shipped in the repo parse and are discoverable — including `verify`,
which the system prompt tells the model to load before claiming a task done."""

import subprocess
import sys
from pathlib import Path

from localagent.skills import SkillManager

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_SKILLS = REPO_ROOT / "localagent" / "builtins" / "skills"


def test_shipped_skills_load():
    mgr = SkillManager([BUILTIN_SKILLS])
    names = {s.name for s in mgr.all()}
    assert {
        "verify", "code-review", "git-commit", "deep-research", "changelog",
        "security-review", "document-codebase", "pr-review", "artifact-design",
    } <= names


def test_verify_skill_is_well_formed():
    mgr = SkillManager([BUILTIN_SKILLS])
    verify = mgr.get("verify")
    assert verify is not None
    # Frontmatter parsed (description didn't fall back to the placeholder)...
    assert verify.description and verify.description != "(no description)"
    # ...and the body (the actual procedure) survived the frontmatter split.
    assert "run" in verify.body.lower()
    assert len(verify.body.strip()) > 100


def test_changelog_skill_ships_a_runnable_helper():
    mgr = SkillManager([BUILTIN_SKILLS])
    cl = mgr.get("changelog")
    assert cl is not None
    script = cl.path.parent / "changelog.py"
    assert script.is_file()  # the skill bundles an executable, not just prose
    # And it actually runs against this repo's history.
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "## Changes" in proc.stdout


def test_new_builtin_skills_load():
    mgr = SkillManager([BUILTIN_SKILLS])
    for name in ("debug", "test-writing", "refactor-simplify"):
        s = mgr.get(name)
        assert s is not None, name
        assert len(s.description) <= 130  # short enough to survive the catalog cap
        assert "run_shell" in s.body  # concrete steps use real tool names


def test_deep_research_guidance_is_conditional_on_toolset():
    # Read-only agents (explore/plan) can load this skill but lack deep_research,
    # ask_user, and spawn_agents — the instructions must not assume them.
    body = SkillManager([BUILTIN_SKILLS]).get("deep-research").body
    assert "if you have" in body.lower()
    assert "Otherwise chain" in body  # the web_search + web_fetch fallback


def test_code_review_skill_specifies_an_output_format():
    body = SkillManager([BUILTIN_SKILLS]).get("code-review").body
    assert "[HIGH]" in body  # one-line-per-finding format with a severity tag
    assert "Verdict:" in body  # and a closing verdict line


# --- discovery layout + invocation (the Agent wires the layers) -------------

def _write_skill(folder: Path, name: str, desc: str, body: str) -> None:
    d = folder / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n{body}")


def test_claude_skills_are_discovered_without_config(make_agent, tmp_path):
    # A project authored for Claude (.claude/skills) is navigable by Loca out of the box.
    _write_skill(tmp_path / ".claude" / "skills", "demo", "A demo skill.", "Do it with $ARGUMENTS.")
    agent = make_agent()
    assert agent.skills.get("demo") is not None


def test_native_loca_skill_overrides_claude_one(make_agent, tmp_path):
    # Same name in both: the native .loca/skills layer wins (it's added last).
    _write_skill(tmp_path / ".claude" / "skills", "demo", "claude version", "claude body")
    _write_skill(tmp_path / ".loca" / "skills", "demo", "loca version", "loca body")
    agent = make_agent()
    assert agent.skills.get("demo").description == "loca version"


def test_run_skill_substitutes_arguments_and_runs_a_turn(make_agent, tmp_path):
    _write_skill(tmp_path / ".loca" / "skills", "house", "Find housing.", "Research housing in $ARGUMENTS now.")
    agent = make_agent()
    captured = {}
    agent.run_turn = lambda content: captured.setdefault("prompt", content) or ""
    agent.run_skill("house", "Nashville, TN")
    assert "house" in captured["prompt"]
    assert "Research housing in Nashville, TN now." in captured["prompt"]


def test_slash_invokes_skill_via_run_skill(make_agent, tmp_path):
    """`_slash` hands the turn back rather than running it inline, so a skill gets
    the same live input area, interrupt handling and autosave as a typed message
    (see tests/test_slash_turns.py)."""
    import localagent.cli as cli

    _write_skill(tmp_path / ".loca" / "skills", "house", "Find housing.", "Research $ARGUMENTS.")
    agent = make_agent()
    calls = {}
    agent.run_skill = lambda name, arg: calls.update(name=name, arg=arg)

    outcome = cli._slash(agent, "/house Omaha, NE")

    assert isinstance(outcome, cli.PendingTurn)
    assert outcome is not False  # the REPL keeps going
    assert calls == {}
    outcome.run()
    assert calls == {"name": "house", "arg": "Omaha, NE"}
