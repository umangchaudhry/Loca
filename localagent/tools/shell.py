"""Shell / CLI execution tool — how Loca runs commands on your machine."""

from __future__ import annotations

import subprocess
from typing import Any

from .base import Tool, ToolContext


def _run_shell(args: dict[str, Any], ctx: ToolContext) -> str:
    command = args["command"].strip()
    if not command:
        return "Error: empty command."

    if ctx.permissions.plan_mode and not ctx.permissions.is_read_only(command):
        return (
            "Blocked: plan mode is read-only, and this command may change state. "
            "Investigate with the read_file / grep / glob tools, or with commands that "
            "only read: ls, cat, head, tail, wc, grep, rg, diff, find (without -delete "
            "or -exec), and git status/log/diff/show/blame/rev-parse. Note `sed`, `awk` "
            "and `env` are NOT allowed here (sed -i and awk can write files, env can run "
            "anything). Then call present_plan and wait for approval."
        )

    ok, reason = ctx.permissions.gate_shell(command)
    if not ok:
        return reason or "Denied: command was not run."

    cwd = ctx.resolve(args.get("cwd", "."))
    timeout = int(args.get("timeout", ctx.config.shell_timeout))
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s."

    parts = [f"$ {command}", f"(exit code: {proc.returncode})"]
    if proc.stdout:
        parts.append("--- stdout ---\n" + proc.stdout.rstrip())
    if proc.stderr:
        parts.append("--- stderr ---\n" + proc.stderr.rstrip())
    if not proc.stdout and not proc.stderr:
        parts.append("(no output)")
    return ctx.truncate("\n".join(parts))


TOOLS = [
    Tool(
        name="run_shell",
        description=(
            "Run a shell command on the local machine and return its stdout, stderr, and exit code. "
            "Use this for any CLI task: git, build tools, package managers, file inspection, scripts, etc. "
            "Commands run in the workspace directory by default. Prefer a single command per call."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to execute."},
                "cwd": {"type": "string", "description": "Working directory (relative to workspace). Optional."},
                "timeout": {"type": "integer", "description": "Timeout in seconds. Optional."},
            },
            "required": ["command"],
        },
        run=_run_shell,
    ),
]
