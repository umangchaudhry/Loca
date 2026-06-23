"""User-defined slash commands loaded from markdown files.

Drop ``name.md`` files in the commands directory (default ``.loca/commands``)
and invoke them as ``/name [args]``. The file body is a prompt template sent as
a user turn. Substitutions:

* ``$ARGUMENTS`` - everything after the command name
* ``$1``..``$9``  - individual whitespace-separated arguments

Optional frontmatter (``---`` block) may set ``description``.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Command:
    name: str
    description: str
    template: str

    def render(self, args: str) -> str:
        text = self.template.replace("$ARGUMENTS", args)
        try:
            parts = shlex.split(args)
        except ValueError:
            parts = args.split()
        for i in range(1, 10):
            text = text.replace(f"${i}", parts[i - 1] if i <= len(parts) else "")
        return text


def _parse(text: str) -> tuple[str, str]:
    """Return (description, body), honoring a simple --- frontmatter block."""
    description = ""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            block = text[3:end]
            body = text[end + 4:].lstrip("\n")
            for line in block.splitlines():
                if line.lower().strip().startswith("description:"):
                    description = line.split(":", 1)[1].strip()
            return description, body
    return description, text


class CommandManager:
    def __init__(self, dirs: "Path | list[Path]"):
        # One dir (back-compat) or several loaded in order; project commands
        # override global (~/.loca/commands) ones by name.
        self.dirs = [dirs] if isinstance(dirs, (str, Path)) else list(dirs)
        self._commands: dict[str, Command] = {}
        self.reload()

    def reload(self) -> None:
        self._commands.clear()
        for d in self.dirs:
            d = Path(d)
            if not d.is_dir():
                continue
            for md in sorted(d.glob("*.md")):
                desc, body = _parse(md.read_text(encoding="utf-8", errors="replace"))
                name = md.stem
                self._commands[name] = Command(name=name, description=desc or "(custom command)", template=body)

    def get(self, name: str) -> Command | None:
        return self._commands.get(name)

    def all(self) -> list[Command]:
        return list(self._commands.values())

    def catalog(self) -> str:
        if not self._commands:
            return "(no custom commands)"
        return "\n".join(f"  /{c.name} — {c.description}" for c in self.all())
