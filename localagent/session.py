"""Save and resume conversations.

Sessions are stored as JSON under ``~/.loca/sessions/`` (override with
``LOCA_SESSIONS_DIR``). A session captures the full message history plus the
tier / effort / plan-mode / workspace so resuming restores where you left off.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agent import Agent

SCHEMA = 1


def sessions_dir() -> Path:
    base = os.environ.get("LOCA_SESSIONS_DIR")
    path = Path(base) if base else Path.home() / ".loca" / "sessions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path(name: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    return sessions_dir() / f"{safe}.json"


def list_sessions() -> list[str]:
    return sorted(p.stem for p in sessions_dir().glob("*.json"))


def save(agent: "Agent", name: str | None = None) -> str:
    name = name or time.strftime("session-%Y%m%d-%H%M%S")
    data = {
        "schema": SCHEMA,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tier": agent.main.tier,
        "effort": agent.config.effort,
        "routing_mode": agent.config.routing_mode,
        "plan_mode": agent.plan_mode,
        "workspace": str(agent.workspace),
        "todos": agent.todos,
        "messages": agent.messages,
    }
    _path(name).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return name


def resume(agent: "Agent", name: str) -> str:
    path = _path(name)
    if not path.is_file():
        raise FileNotFoundError(f"No saved session named {name!r} in {sessions_dir()}")
    data = json.loads(path.read_text(encoding="utf-8"))
    messages = data.get("messages")
    if not messages:
        raise ValueError("Session file has no messages.")

    agent.main.messages = messages  # includes the original system prompt at [0]
    if data.get("tier") and agent.models.has_tier(data["tier"]):
        agent.main.tier = data["tier"]
    if data.get("effort"):
        try:
            agent.config.effort = data["effort"]
        except Exception:
            pass
    if "routing_mode" in data:
        agent.config.routing_mode = data["routing_mode"]
    agent.set_plan_mode(bool(data.get("plan_mode", False)))  # also refreshes system
    # set_plan_mode rewrote messages[0]; restore the saved system prompt instead.
    agent.main.messages = messages
    agent.todos = data.get("todos", [])
    return f"Resumed {name!r} ({len(messages)} messages, tier={agent.main.tier}, effort={agent.config.effort})"
