"""Lifecycle hooks: run user-configured shell commands at key points.

Configure in loca.toml as an array of tables::

    [[hooks]]
    event = "PostToolUse"
    matcher = "edit_file"        # optional tool-name glob (PreToolUse/PostToolUse)
    command = "ruff format ."

Events: SessionStart, UserPromptSubmit, PreToolUse, PostToolUse, Stop.

The hook command receives JSON on stdin and these env vars: LOCA_EVENT,
LOCA_TOOL_NAME, LOCA_TOOL_ARGS (JSON), LOCA_WORKSPACE. For PreToolUse, a
non-zero exit code BLOCKS the tool and the command's output is returned to the
model as the reason. For other events, stdout is surfaced as feedback/context.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

from rich.console import Console
from rich.markup import escape

EVENTS = {"SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"}


@dataclass
class HookOutcome:
    blocked: bool = False
    output: str = ""


class HookManager:
    def __init__(self, hooks: list[dict], console: Console, workspace: Path, timeout: int = 60):
        self.console = console
        self.workspace = workspace
        self.timeout = timeout
        self.hooks: list[dict] = []
        for h in hooks or []:
            if isinstance(h, dict) and h.get("event") in EVENTS and h.get("command"):
                self.hooks.append(h)

    def _matching(self, event: str, tool_name: str | None):
        for h in self.hooks:
            if h["event"] != event:
                continue
            matcher = h.get("matcher")
            if matcher:
                if tool_name is None or not fnmatch(tool_name, matcher):
                    continue
            yield h

    def run(self, event: str, *, tool_name: str | None = None, payload: dict | None = None) -> HookOutcome:
        outcome = HookOutcome()
        matches = list(self._matching(event, tool_name))
        if not matches:
            return outcome
        env_args = json.dumps((payload or {}).get("args", {}))
        stdin = json.dumps(payload or {})
        for h in matches:
            try:
                proc = subprocess.run(
                    h["command"], shell=True, cwd=str(self.workspace), text=True,
                    input=stdin, capture_output=True, timeout=self.timeout,
                    env={
                        "LOCA_EVENT": event,
                        "LOCA_TOOL_NAME": tool_name or "",
                        "LOCA_TOOL_ARGS": env_args,
                        "LOCA_WORKSPACE": str(self.workspace),
                        "PATH": _path_env(),
                    },
                )
            except Exception as exc:
                self.console.print(f"[red]Hook error ({event}): {escape(str(exc))}[/red]")
                continue
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            combined = "\n".join(p for p in (out, err) if p)
            if event == "PreToolUse" and proc.returncode != 0:
                outcome.blocked = True
                outcome.output = combined or f"hook exited {proc.returncode}"
            elif combined:
                outcome.output = (outcome.output + "\n" + combined).strip() if outcome.output else combined
        return outcome


def _path_env() -> str:
    import os

    return os.environ.get("PATH", "/usr/bin:/bin")
