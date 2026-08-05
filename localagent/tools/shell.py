"""Shell / CLI execution tool — how Loca runs commands on your machine."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from typing import Any

from ..background import kill_tree, popen_kwargs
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
    timeout = int(args.get("timeout") or ctx.config.shell_timeout)
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,  # an interactive command must fail, not eat the user's keys
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **popen_kwargs(),
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # Kill the whole process group: terminating the shell alone left the real
        # command (a dev server, a test runner) running untracked.
        kill_tree(proc)
        out, err = proc.communicate()
        partial = "\n".join(
            part for part in (
                ("--- stdout so far ---\n" + out.rstrip()) if out else "",
                ("--- stderr so far ---\n" + err.rstrip()) if err else "",
            ) if part
        )
        return ctx.truncate(
            f"Error: `{command}` timed out after {timeout}s and was killed (with its child "
            "processes). If it is a long-running process such as a dev server or a watcher, "
            "start it with run_background instead; otherwise pass a larger timeout.\n"
            + (partial or "(no output before the timeout)")
        )
    proc = SimpleNamespace(returncode=proc.returncode, stdout=out, stderr=err)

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
