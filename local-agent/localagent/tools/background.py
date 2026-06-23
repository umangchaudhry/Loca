"""Tools for background processes: start, poll output, and kill."""

from __future__ import annotations

from typing import Any

from .base import Tool, ToolContext


def _run_background(args: dict[str, Any], ctx: ToolContext) -> str:
    command = args.get("command", "").strip()
    if not command:
        return "Error: empty command."
    if ctx.core is None:
        return "Error: background jobs unavailable in this context."
    if ctx.permissions.plan_mode and not ctx.permissions.is_read_only(command):
        return "Blocked: plan mode is read-only; cannot start background processes."
    ok, reason = ctx.permissions.gate_shell(command)
    if not ok:
        return reason or "Denied: command was not started."
    cwd = ctx.resolve(args["cwd"]) if args.get("cwd") else None
    job = ctx.core.background.start(command, cwd)
    return f"Started {job.id}: {command}\nUse check_background('{job.id}') to read its output."


def _check_background(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.core is None:
        return "Error: background jobs unavailable."
    bg = ctx.core.background
    job_id = args.get("id")
    if not job_id:
        jobs = bg.list()
        if not jobs:
            return "No background jobs."
        return "\n".join(f"{j.id} [{j.status()}]: {j.command}" for j in jobs)
    job = bg.get(job_id)
    if job is None:
        return f"Error: no background job '{job_id}'."
    out = job.new_output()
    header = f"{job.id} [{job.status()}]"
    return ctx.truncate(f"{header}\n{out}" if out else f"{header}\n(no new output)")


def _kill_background(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.core is None:
        return "Error: background jobs unavailable."
    job = ctx.core.background.get(args.get("id", ""))
    if job is None:
        return f"Error: no background job '{args.get('id')}'."
    job.kill()
    return f"Killed {job.id}."


TOOLS = [
    Tool(
        name="run_background",
        description=(
            "Start a long-running shell command in the background (e.g. a dev server, "
            "a watch/build task) and keep working. Returns a job id; poll it with "
            "check_background. Subject to the same permission rules as run_shell."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {"type": "string", "description": "Working directory. Optional."},
            },
            "required": ["command"],
        },
        run=_run_background,
    ),
    Tool(
        name="check_background",
        description="Read new output from a background job (or list all jobs if no id is given).",
        parameters={
            "type": "object",
            "properties": {"id": {"type": "string", "description": "Job id, e.g. 'bg1'. Omit to list all."}},
        },
        run=_check_background,
    ),
    Tool(
        name="kill_background",
        description="Terminate a background job by id.",
        parameters={
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
        run=_kill_background,
    ),
]
