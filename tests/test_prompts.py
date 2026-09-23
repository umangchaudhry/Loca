"""The system prompt tells the model where persistent memory lives, so global
rules ("always X, in all projects") land in ~/.loca/AGENTS.md instead of the
model improvising (regression: it crawled the filesystem looking for projects
to edit). Plus the load-bearing steering for weak local models: search via the
free grep/glob tools, line-number stripping before edit_file, git safety, a
tier block only when tiers actually exist, and memory in sub-agent prompts."""

from pathlib import Path

from localagent.agentdefs import AgentDef
from localagent.config import Config, ModelSpec
from localagent.llm import ModelRegistry
from localagent.memory import USER_MEMORY
from localagent.prompts import (
    SUBAGENT_MEMORY_CAP,
    build_named_subagent_prompt,
    build_subagent_prompt,
    build_system_prompt,
)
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


def test_search_is_steered_to_grep_glob_tools_not_shell(tmp_path):
    text = _prompt(tmp_path)
    # Regression: this line sent every search through the permission-gated shell.
    assert "Prefer the run_shell tool" not in text
    assert "searching with grep/rg/find" not in text
    # Search belongs to the free grep/glob tools; shell is for real commands.
    assert "use the grep and glob TOOLS" in text
    assert "NOT run search commands" in text


def test_edit_guidance_shows_line_number_stripping(tmp_path):
    # Regression: models copied read_file's "   42\t" prefix into old_string.
    text = _prompt(tmp_path)
    assert 'WRONG: old_string = "   42\\tdef parse(x):"' in text
    assert 'RIGHT: old_string = "def parse(x):"' in text


def test_run_shell_semantics_are_documented(tmp_path):
    text = _prompt(tmp_path)
    assert "FRESH shell" in text and "cwd" in text  # cd does not persist
    assert "hang until the timeout" in text  # interactive commands
    assert "truncated" in text  # long output


def test_git_safety_rules_present(tmp_path):
    text = _prompt(tmp_path)
    assert "NEVER push, force-push, amend, rebase" in text
    assert "Commit only when asked" in text


def test_batching_is_described_as_sequential_not_parallel(tmp_path):
    text = _prompt(tmp_path)
    assert "INDEPENDENT tool calls in ONE reply" in text
    assert "fewer model round trips, not parallelism" in text


def test_models_block_omitted_for_a_single_tier(tmp_path):
    # A single implicit tier: nothing to choose between, so no tier lecture.
    text = _prompt(tmp_path)
    assert "Available model tiers" not in text
    assert "Multiple model tiers" not in text
    assert "spawn_agent" in text  # the short sub-agent pointer remains


def test_models_block_present_with_multiple_tiers(tmp_path):
    cfg = Config(
        workspace=str(tmp_path),
        models={"small": ModelSpec(model="s"), "large": ModelSpec(model="l")},
    )
    text = build_system_prompt(
        cfg, SkillManager([BUILTIN_SKILLS]), tmp_path, ModelRegistry(cfg)
    )
    assert "Available model tiers" in text
    assert "- small" in text and "- large" in text
    # 'explore' and 'plan' are read-only, so "same tools" was a false promise.
    assert "has the same tools" not in text


def test_subagent_prompts_carry_memory_when_given(tmp_path):
    cfg = Config(workspace=str(tmp_path))
    skills = SkillManager([BUILTIN_SKILLS])
    plain = build_subagent_prompt(cfg, skills, tmp_path, "default", memory="ALWAYS USE TABS")
    assert "ALWAYS USE TABS" in plain
    assert "MUST" in plain  # labeled as rules to follow, not FYI

    adef = AgentDef(name="x", description="d", body="b")
    named = build_named_subagent_prompt(adef, skills, tmp_path, "default", memory="ALWAYS USE TABS")
    assert "ALWAYS USE TABS" in named

    # Default-safe: builders work (and stay quiet) before agent.py passes memory.
    bare = build_subagent_prompt(cfg, skills, tmp_path, "default")
    assert "MUST follow" not in bare


def test_subagent_memory_is_capped(tmp_path):
    cfg = Config(workspace=str(tmp_path))
    skills = SkillManager([BUILTIN_SKILLS])
    text = build_subagent_prompt(cfg, skills, tmp_path, "default", memory="R" * 10_000)
    assert "R" * SUBAGENT_MEMORY_CAP in text
    assert "R" * (SUBAGENT_MEMORY_CAP + 1) not in text


def test_subagents_get_the_line_number_stripping_rule(tmp_path):
    cfg = Config(workspace=str(tmp_path))
    skills = SkillManager([BUILTIN_SKILLS])
    plain = build_subagent_prompt(cfg, skills, tmp_path, "default")
    assert 'WRONG: old_string = "   42\\tdef parse(x):"' in plain

    editor = AgentDef(name="e", description="d", body="b", tools=["read_file", "edit_file"])
    assert "WRONG: old_string" in build_named_subagent_prompt(editor, skills, tmp_path, "default")
    # Read-only named agents can't edit, so they skip the edit rules entirely.
    reader = AgentDef(name="r", description="d", body="b", tools=["read_file", "grep"])
    assert "WRONG: old_string" not in build_named_subagent_prompt(reader, skills, tmp_path, "default")


def test_skill_catalog_caps_long_descriptions(tmp_path):
    d = tmp_path / "skills" / "wordy"
    d.mkdir(parents=True)
    long_desc = ("verbose " * 60).strip()  # ~480 chars
    (d / "SKILL.md").write_text(f"---\nname: wordy\ndescription: {long_desc}\n---\nbody\n")
    catalog = SkillManager([tmp_path / "skills"]).catalog()
    line = next(ln for ln in catalog.splitlines() if ln.startswith("- wordy: "))
    desc = line.split(": ", 1)[1]
    assert len(desc) <= 121  # 120-char cap plus the ellipsis
    assert desc.endswith("…")
    assert not desc[:-1].endswith(" ")  # cut on a word boundary, no dangling space


def test_memory_is_framed_as_rules_to_act_on(tmp_path, monkeypatch):
    """The block was headed "Memory contents:" — notes, not instructions. A small
    model read a "search the web before discussing AI" rule there and answered
    from training data anyway. Sub-agents were already told memory is binding."""
    import localagent.memory as memory

    monkeypatch.setattr(memory, "USER_MEMORY", tmp_path / "no-global.md")
    (tmp_path / "AGENTS.md").write_text("- Always search before discussing AI.\n")

    prompt = _prompt(tmp_path)

    assert "Memory contents:" not in prompt
    head = prompt.index("Standing rules from memory")
    assert "follow them like everything above" in prompt[head:]
    assert "BEFORE answering" in prompt[head:]
    assert prompt.index("Always search before discussing AI.") > head


def test_web_guidance_names_the_tools_only_when_web_is_enabled(tmp_path, monkeypatch):
    import localagent.memory as memory

    monkeypatch.setattr(memory, "USER_MEMORY", tmp_path / "no-global.md")  # hermetic
    (tmp_path / "AGENTS.md").write_text("- Search before discussing AI.\n")
    on = build_system_prompt(
        Config(workspace=str(tmp_path), enable_web=True),
        SkillManager([BUILTIN_SKILLS]), tmp_path, ModelRegistry(Config(workspace=str(tmp_path))),
    )
    off = build_system_prompt(
        Config(workspace=str(tmp_path), enable_web=False),
        SkillManager([BUILTIN_SKILLS]), tmp_path, ModelRegistry(Config(workspace=str(tmp_path))),
    )
    assert "Web & currency:" in on and "call web_search FIRST" in on
    assert "training data is stale" in on
    assert "Web & currency:" not in off and "web_search" not in off


def test_web_search_schema_says_when_it_is_mandatory():
    from localagent.tools.web import TOOLS

    desc = next(t.description for t in TOOLS if t.name == "web_search")
    assert "FIRST" in desc and "training data" in desc
