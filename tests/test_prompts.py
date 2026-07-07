"""The system prompt tells the model where persistent memory lives, so global
rules ("always X, in all projects") land in ~/.loca/AGENTS.md instead of the
model improvising (regression: it crawled the filesystem looking for projects
to edit)."""

from pathlib import Path

from localagent.config import Config
from localagent.llm import ModelRegistry
from localagent.memory import USER_MEMORY
from localagent.prompts import build_system_prompt
from localagent.skills import SkillManager

BUILTIN_SKILLS = Path(__file__).resolve().parent.parent / "localagent" / "builtins" / "skills"


def _prompt(tmp_path: Path) -> str:
    cfg = Config(workspace=str(tmp_path))
    return build_system_prompt(
        cfg, SkillManager([BUILTIN_SKILLS]), tmp_path, ModelRegistry(cfg)
    )


def test_prompt_names_both_memory_locations(tmp_path):
    text = _prompt(tmp_path)
    assert str(USER_MEMORY) in text  # user-global: rules for all projects
    assert str(tmp_path / "AGENTS.md") in text  # project memory


def test_prompt_says_global_rules_need_no_project_visits(tmp_path):
    assert "no need to visit or edit other projects" in _prompt(tmp_path)
