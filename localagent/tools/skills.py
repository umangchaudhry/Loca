"""Tools for listing and loading skills on demand."""

from __future__ import annotations

from typing import Any

from .base import Tool, ToolContext


def _list_skills(args: dict[str, Any], ctx: ToolContext) -> str:
    skills = ctx.skills.all()
    if not skills:
        return "No skills are installed. Add folders with a SKILL.md under the skills directory."
    return "\n".join(f"- {s.name}: {s.description}" for s in skills)


def _load_skill(args: dict[str, Any], ctx: ToolContext) -> str:
    name = args["name"]
    skill = ctx.skills.get(name)
    if skill is None:
        available = ", ".join(s.name for s in ctx.skills.all()) or "(none)"
        return f"Error: no skill named '{name}'. Available: {available}"
    header = (
        f"Loaded skill '{skill.name}'. Skill directory: {skill.dir}\n"
        f"Follow these instructions:\n\n"
    )
    return ctx.truncate(header + skill.body)


TOOLS = [
    Tool(
        name="list_skills",
        description="List the skills available to load, with their descriptions.",
        parameters={"type": "object", "properties": {}},
        run=_list_skills,
    ),
    Tool(
        name="load_skill",
        description=(
            "Load a skill's full instructions into context by name. Call this when a task matches "
            "a skill's description, then follow the returned instructions."
        ),
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "description": "The skill name to load."}},
            "required": ["name"],
        },
        run=_load_skill,
    ),
]
