"""Save and resume conversations.

Sessions live under ``~/.loca/sessions/`` (override with ``LOCA_SESSIONS_DIR``).
Explicit ``/save`` writes a named session in that directory; every turn also writes an
automatic snapshot under a per-project subdirectory, so a crash, a Ctrl-C or a plain
``/exit`` costs at most the turn in flight — before this, anything not manually saved
was simply gone.

A snapshot is the whole file rather than an append-only log because compaction rewrites
the history in place: an appended log would drift out of sync with what the agent
actually holds.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agent import Agent

# 2: adds seen_files (the read-before-edit state) and permission_mode. Without
# seen_files, every edit after a resume was blocked until the file was read again.
SCHEMA = 2

AUTOSAVE_NAME = "latest.json"


def sessions_dir() -> Path:
    base = os.environ.get("LOCA_SESSIONS_DIR")
    path = Path(base) if base else Path.home() / ".loca" / "sessions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_dir(workspace: Path | str, create: bool = True) -> Path:
    """Where this project's automatic snapshots go.

    Keyed by a hash of the absolute path so two projects never share a snapshot —
    resuming the wrong conversation in the wrong directory is worse than not resuming.
    ``create=False`` just computes the path: callers that may never write anything
    (the checkpoint store, for a session that changes no files) should not leave an
    empty directory behind merely for having started.
    """
    resolved = str(Path(workspace).expanduser().resolve())
    digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]
    base = Path(os.environ.get("LOCA_SESSIONS_DIR") or Path.home() / ".loca" / "sessions")
    path = base / f"p-{digest}"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _path(name: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    return sessions_dir() / f"{safe}.json"


def list_sessions() -> list[str]:
    return sorted(p.stem for p in sessions_dir().glob("*.json"))


def _snapshot(agent: "Agent") -> dict[str, Any]:
    ctx = agent.registry.ctx
    return {
        "schema": SCHEMA,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tier": agent.main.tier,
        "effort": agent.config.effort,
        "routing_mode": agent.config.routing_mode,
        "permission_mode": agent.permissions.mode,
        "plan_mode": agent.plan_mode,
        "workspace": str(agent.workspace),
        "todos": agent.todos,
        # (mtime, size, whole-file?) per path — restored so edits stay grounded.
        "seen_files": {k: list(v) for k, v in ctx.seen_files.items()},
        "messages": agent.messages,
    }


def _write_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write via a temp file + rename: an interrupted save must not leave a corrupt
    session that only fails later, at resume time."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def save(agent: "Agent", name: str | None = None) -> str:
    name = name or time.strftime("session-%Y%m%d-%H%M%S")
    _write_atomic(_path(name), _snapshot(agent))
    return name


def autosave(agent: "Agent") -> Path | None:
    """Snapshot this project's conversation. Never raises — a full disk must not end
    the session it is trying to protect."""
    try:
        if len(agent.messages) <= 1:
            return None
        path = project_dir(agent.workspace) / AUTOSAVE_NAME
        _write_atomic(path, _snapshot(agent))
        return path
    except Exception:
        return None


def _restore(agent: "Agent", data: dict[str, Any], label: str) -> str:
    from .config import VALID_EFFORT, VALID_MODES, VALID_ROUTING

    messages = data.get("messages")
    if not messages:
        raise ValueError("Session file has no messages.")

    agent.main.messages = messages
    agent.main.turn_user_msg = None
    if data.get("tier") and agent.models.has_tier(data["tier"]):
        agent.main.tier = data["tier"]
    # Validate before assigning: a hand-edited or older session file used to install a
    # value that only blew up on the next turn.
    if data.get("effort") in VALID_EFFORT:
        agent.config.effort = data["effort"]
    if data.get("routing_mode") in VALID_ROUTING:
        agent.config.routing_mode = data["routing_mode"]
    if data.get("permission_mode") in VALID_MODES:
        agent.permissions.set_mode(data["permission_mode"])
    agent.todos = data.get("todos", [])
    ctx = agent.registry.ctx
    ctx.seen_files.clear()
    for path, stamp in (data.get("seen_files") or {}).items():
        try:
            mtime, size, full = stamp
            ctx.seen_files[path] = (int(mtime), int(size), bool(full))
        except Exception:
            continue
    # set_plan_mode refreshes the system prompt, which is what we want: skills, memory
    # and the tier list may have changed since the session was written, and the saved
    # prompt would silently pin the old ones.
    agent.set_plan_mode(bool(data.get("plan_mode", False)))
    agent.refresh_system()

    note = ""
    saved_ws = data.get("workspace")
    if saved_ws and Path(saved_ws) != agent.workspace:
        note = (
            f"\n[note] this session was recorded in {saved_ws}; you are now in "
            f"{agent.workspace}"
        )
    return (
        f"Resumed {label} ({len(messages)} messages, tier={agent.main.tier}, "
        f"effort={agent.config.effort}){note}"
    )


def resume(agent: "Agent", name: str) -> str:
    path = _path(name)
    if not path.is_file():
        raise FileNotFoundError(f"No saved session named {name!r} in {sessions_dir()}")
    return _restore(agent, json.loads(path.read_text(encoding="utf-8")), repr(name))


def resume_path(agent: "Agent", path: Path) -> str:
    return _restore(agent, json.loads(path.read_text(encoding="utf-8")), path.stem)


def load_latest(agent: "Agent") -> str | None:
    """Resume this project's automatic snapshot (``--continue``)."""
    path = project_dir(agent.workspace) / AUTOSAVE_NAME
    if not path.is_file():
        return None
    try:
        return _restore(agent, json.loads(path.read_text(encoding="utf-8")), "the last session")
    except Exception as exc:
        return f"Could not resume the last session: {type(exc).__name__}: {exc}"


def entries(workspace: Path | str | None = None) -> list[dict[str, Any]]:
    """Resumable sessions, newest first: named saves plus this project's snapshot.

    Each entry carries a preview of the first user message, because a list of
    "session-20260805-141233" stems tells the user nothing about which one they want.
    """
    paths = list(sessions_dir().glob("*.json"))
    if workspace is not None:
        paths += list(project_dir(workspace).glob("*.json"))
    found = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        found.append({
            "path": path,
            "name": "last session" if path.name == AUTOSAVE_NAME else path.stem,
            "saved_at": data.get("saved_at", ""),
            "messages": len(data.get("messages") or []),
            "preview": _first_user_text(data.get("messages") or [])[:70],
            "mtime": path.stat().st_mtime,
        })
    found.sort(key=lambda e: e["mtime"], reverse=True)
    return found


def _first_user_text(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("text")
            )
        text = (content or "").strip().replace("\n", " ")
        if text and not text.startswith("["):  # skip injected notes and summaries
            return text
    return "(no user message)"
