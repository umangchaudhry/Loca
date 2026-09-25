"""The slash-command catalogue, with or without a live session.

The work view can ask its agent what skills and commands exist. The home screen
cannot — there is no agent yet — but the prompt there still has to behave like
Loca's prompt, so the built-ins and the global (``~/.loca``) layer are read
directly instead.

Built-ins are parsed out of the CLI's own help text rather than listed again
here, so the completion menu cannot drift from the commands that exist.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from localagent import cli as loca_cli
from localagent.commands import CommandManager
from localagent.skills import SkillManager

_HELP_LINE = re.compile(r"^ {2}(/[\w-]+(?:, ?/[\w-]+)?)\s*(\\?\[[^\]]*\])?\s{2,}(.+)$")


def builtins() -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    for line in getattr(loca_cli, "HELP", "").splitlines():
        match = _HELP_LINE.match(line)
        if not match:
            continue
        for name in match.group(1).split(","):
            found.append({
                "name": name.strip(),
                "arg": (match.group(2) or "").replace("\\", ""),
                "desc": match.group(3).strip().replace("\\[", "["),
                "kind": "builtin",
            })
    return found


def catalogue(
    skills: Any = None, commands: Any = None, mcp: Any = None
) -> list[dict[str, str]]:
    """Every slash command the prompt should complete.

    ``skills``/``commands``/``mcp`` are a session's managers when there is one;
    without them the global layer is loaded, so the home prompt still completes
    the skills installed under ``~/.loca``."""
    if skills is None and commands is None:
        skills, commands = _global_layers()
    found = builtins()
    try:
        for skill in skills.all() if skills else []:
            found.append({
                "name": f"/{skill.name}", "arg": "", "kind": "skill",
                "desc": (skill.description or "")[:120],
            })
        for command in commands.all() if commands else []:
            found.append({
                "name": f"/{command.name}", "arg": "", "kind": "command",
                "desc": (command.description or "")[:120],
            })
        taken = {entry["name"] for entry in found}
        for name in mcp.prompt_names() if mcp else []:
            if f"/{name}" not in taken:  # as in the CLI, commands win a clash
                args = mcp.prompt_arguments(name)
                found.append({
                    "name": f"/{name}", "kind": "mcp", "desc": "MCP prompt",
                    "arg": " ".join(f"[{a}]" for a in args),
                })
    except Exception:
        pass  # a malformed skill file must not cost the prompt its completion
    return found


def _global_layers() -> tuple[SkillManager | None, CommandManager | None]:
    try:
        import localagent

        home = Path.home() / ".loca"
        packaged = Path(localagent.__file__).resolve().parent / "builtins"
        return (
            SkillManager([packaged / "skills", home / "skills"]),
            CommandManager([home / "commands"]),
        )
    except Exception:
        return None, None
