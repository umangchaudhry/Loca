"""Lifecycle hooks: run user-configured shell commands at key points.

Configure in loca.toml as an array of tables::

    [[hooks]]
    event = "PostToolUse"
    matcher = "edit_file"        # optional tool-name glob (PreToolUse/PostToolUse)
    command = "ruff format ."
    timeout = 10                 # optional seconds; default = config.hook_timeout

Events: SessionStart, UserPromptSubmit, PreToolUse, PostToolUse, Stop (matched
case-insensitively). Entries with an unknown event, no command, or a bad
timeout are kept on ``HookManager.invalid`` with the reason and shown by the
/hooks command instead of being silently dropped.

The command runs with the full parent environment (PATH, HOME, virtualenvs, …)
plus LOCA_EVENT, LOCA_TOOL_NAME, LOCA_TOOL_ARGS (JSON), and LOCA_WORKSPACE. On
stdin it receives a JSON payload carrying both Loca's original keys (``tool``,
``args``, plus event extras such as ``result``, ``prompt``, or ``final``) and
the Claude Code-compatible names ``hook_event_name``, ``tool_name``, and
``tool_input`` — hooks written for either dialect keep working.

For PreToolUse, a non-zero exit code BLOCKS the tool and the command's output
is returned to the model as the reason; a PreToolUse hook that times out or
crashes also blocks (fail closed — an unreliable guard must not silently wave
the tool through). Other events fail open with a console warning, and their
stdout/stderr is surfaced as feedback/context, clipped to ~4000 characters.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

from rich.console import Console
from rich.markup import escape

EVENTS = {"SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"}
_CANONICAL = {e.lower(): e for e in EVENTS}

# Hook output is fed into the model's context: clip it head+tail (mirroring
# ToolContext.truncate) so one chatty hook can't flood the conversation.
MAX_HOOK_OUTPUT = 4000


def _clip(text: str, limit: int = MAX_HOOK_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2 :]
    omitted = len(text) - limit
    return f"{head}\n\n... [hook output truncated {omitted} chars] ...\n\n{tail}"


@dataclass
class HookOutcome:
    blocked: bool = False
    output: str = ""


class HookManager:
    def __init__(self, hooks: list[dict], console: Console, workspace: Path, timeout: int = 60):
        self.console = console
        self.workspace = workspace
        self.timeout = timeout  # default seconds per hook (config.hook_timeout)
        self.hooks: list[dict] = []
        # Rejected entries with why — surfaced by /hooks instead of vanishing.
        self.invalid: list[tuple[dict, str]] = []
        for h in hooks or []:
            if not isinstance(h, dict):
                self.invalid.append(({"command": repr(h)}, "not a table of key/value pairs"))
                continue
            event = _CANONICAL.get(str(h.get("event", "")).lower())
            if event is None:
                valid = ", ".join(sorted(EVENTS))
                self.invalid.append((h, f"unknown event {h.get('event')!r} (valid: {valid})"))
                continue
            if not h.get("command"):
                self.invalid.append((h, "missing 'command'"))
                continue
            t = h.get("timeout")
            if t is not None and (
                isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0
            ):
                self.invalid.append((h, f"'timeout' must be a positive number, got {t!r}"))
                continue
            h = dict(h)
            h["event"] = event  # canonical casing
            self.hooks.append(h)

    def describe(self) -> str:
        """Plain-text listing for the /hooks command (escape before printing)."""
        lines = []
        for h in self.hooks:
            matcher = h.get("matcher") or "*"
            timeout = h.get("timeout") or self.timeout
            lines.append(
                f"  - {h['event']} (matcher: {matcher}, timeout: {timeout}s): {h['command']}"
            )
        if not lines:
            lines.append("  (none configured — add [[hooks]] tables to loca.toml)")
        if self.invalid:
            lines.append("Invalid entries (ignored):")
            for h, reason in self.invalid:
                label = h.get("command") or h.get("event") or "?"
                lines.append(f"  - {label}: {reason}")
        return "\n".join(lines)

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
        payload = dict(payload or {})
        # Claude Code-compatible key names alongside Loca's original keys.
        payload.setdefault("hook_event_name", event)
        if tool_name is not None:
            payload.setdefault("tool_name", tool_name)
        if "args" in payload:
            payload.setdefault("tool_input", payload["args"])
        stdin = json.dumps(payload, default=str)
        # Real hooks (ruff, npm, anything in a virtualenv) need the parent
        # environment — inherit it and layer the LOCA_* variables on top.
        env = dict(os.environ)
        env.update(
            LOCA_EVENT=event,
            LOCA_TOOL_NAME=tool_name or "",
            LOCA_TOOL_ARGS=json.dumps(payload.get("args", {}), default=str),
            LOCA_WORKSPACE=str(self.workspace),
        )
        for h in matches:
            try:
                proc = subprocess.run(
                    h["command"], shell=True, cwd=str(self.workspace), text=True,
                    input=stdin, capture_output=True,
                    timeout=h.get("timeout") or self.timeout, env=env,
                )
            except Exception as exc:
                if event == "PreToolUse":
                    # Fail CLOSED: a guard that times out or crashes must block,
                    # not silently disable itself.
                    reason = (
                        f"PreToolUse hook {h['command']!r} failed "
                        f"({type(exc).__name__}: {exc}) so the tool call was blocked. "
                        "Fix or remove this hook."
                    )
                    outcome.blocked = True
                    outcome.output = (outcome.output + "\n" + reason).strip() if outcome.output else reason
                else:
                    # Fail open: a slow formatter must not wedge the session.
                    self.console.print(f"[red]Hook error ({event}): {escape(str(exc))}[/red]")
                continue
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            combined = _clip("\n".join(p for p in (out, err) if p))
            if event == "PreToolUse" and proc.returncode != 0:
                outcome.blocked = True
                reason = combined or f"hook exited {proc.returncode}"
                outcome.output = (outcome.output + "\n" + reason).strip() if outcome.output else reason
            elif combined:
                outcome.output = (outcome.output + "\n" + combined).strip() if outcome.output else combined
        return outcome
