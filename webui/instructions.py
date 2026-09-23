"""Reading and writing Loca's standing instructions.

Loca loads two layers of memory into every system prompt: a user-global
``~/.loca/AGENTS.md`` and the workspace's own ``AGENTS.md`` (whatever
``memory_file`` is set to). They are the place to put "always do it this way",
and until now the only way to edit them was to know they existed and open them
in something else.

Writing one is a normal file write, but it is driven from a browser, so the two
paths that may be written are computed here rather than taken from the request.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from localagent.memory import USER_MEMORY

MAX_BYTES = 200_000

GLOBAL_HELP = (
    "Loaded into every session, in every folder. Put the habits you always want "
    "here: how to run tests, what to never touch, how you like answers written."
)
PROJECT_HELP = (
    "Loaded only when this folder is open, and it wins over the global file. "
    "Put the facts about this project here: what it is, how to run it, its "
    "conventions."
)


def global_path() -> Path:
    return USER_MEMORY


def project_path(workspace: Path | str, memory_file: str = "AGENTS.md") -> Path:
    return Path(workspace) / (memory_file or "AGENTS.md")


def _read(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[:MAX_BYTES]
        exists = True
    except FileNotFoundError:
        text, exists = "", False
    except OSError as exc:
        return {"path": str(path), "text": "", "exists": False, "error": str(exc)}
    return {"path": str(path), "text": text, "exists": exists, "bytes": len(text)}


def read_all(workspace: Path | str | None, memory_file: str = "AGENTS.md") -> dict[str, Any]:
    layers: dict[str, Any] = {"global": {**_read(global_path()), "help": GLOBAL_HELP}}
    if workspace:
        layers["project"] = {
            **_read(project_path(workspace, memory_file)),
            "help": PROJECT_HELP,
            "workspace": str(workspace),
        }
    return layers


def write(scope: str, text: str, workspace: Path | str | None = None,
          memory_file: str = "AGENTS.md") -> dict[str, Any]:
    """Save one layer. ``scope`` picks the path; the request never supplies it."""
    if scope == "global":
        path = global_path()
    elif scope == "project":
        if not workspace:
            return {"ok": False, "error": "No workspace is open."}
        path = project_path(workspace, memory_file)
    else:
        return {"ok": False, "error": f"unknown scope {scope!r}"}

    if len(text) > MAX_BYTES:
        return {"ok": False, "error": "Too long."}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic, like Loca's own session writes: a half-written instruction file
        # would be loaded into the next system prompt as-is.
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "path": str(path), "bytes": len(text)}
