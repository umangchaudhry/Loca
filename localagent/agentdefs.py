"""Named, specialized sub-agent definitions loaded from .loca/agents/*.md.

Each file defines an agent the main loop can delegate to by name (via the
spawn_agent / spawn_agents tools). Frontmatter keys:

    ---
    name: researcher
    description: Read-only codebase explorer.
    tier: small            # optional model tier override
    tools: read_file glob grep list_dir   # optional whitelist (space/comma list)
    ---
    <system prompt body describing how this agent should behave>
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AgentDef:
    name: str
    description: str
    body: str
    tier: str | None = None
    tools: list[str] | None = None  # None => all tools allowed


def _parse(text: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].splitlines():
                if ":" in line:
                    k, _, v = line.partition(":")
                    meta[k.strip().lower()] = v.strip()
            return meta, text[end + 4:].lstrip("\n")
    return meta, text


class AgentDefManager:
    def __init__(self, dirs: "Path | list[Path]"):
        # One dir (back-compat) or several loaded in order; project agents
        # override global (~/.loca/agents) ones by name.
        self.dirs = [dirs] if isinstance(dirs, (str, Path)) else list(dirs)
        self._defs: dict[str, AgentDef] = {}
        self.reload()

    def reload(self) -> None:
        self._defs.clear()
        for d in self.dirs:
            d = Path(d)
            if not d.is_dir():
                continue
            for md in sorted(d.glob("*.md")):
                meta, body = _parse(md.read_text(encoding="utf-8", errors="replace"))
                name = meta.get("name") or md.stem
                tools = None
                if meta.get("tools"):
                    tools = [t for t in re.split(r"[,\s]+", meta["tools"]) if t]
                self._defs[name] = AgentDef(
                    name=name,
                    description=meta.get("description", "(no description)"),
                    body=body.strip(),
                    tier=meta.get("tier") or None,
                    tools=tools,
                )

    def get(self, name: str) -> AgentDef | None:
        return self._defs.get(name)

    def all(self) -> list[AgentDef]:
        return list(self._defs.values())

    def catalog(self) -> str:
        if not self._defs:
            return "(no named agents)"
        return "\n".join(f"- {d.name}: {d.description}" for d in self.all())
