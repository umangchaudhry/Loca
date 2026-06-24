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
        "security-review", "document-codebase", "pr-review",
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
