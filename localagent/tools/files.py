"""File-system tools: read, write, edit, list, make/move/delete."""

from __future__ import annotations

import difflib
import shutil
from pathlib import Path
from typing import Any

from rich.text import Text

from .base import Tool, ToolContext


def _show_diff(ctx: ToolContext, path: Path, old: str, new: str, max_lines: int = 200) -> None:
    """Print a colorized unified diff of a pending change."""
    diff = list(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(),
            fromfile=f"a/{path.name}", tofile=f"b/{path.name}", lineterm="",
        )
    )
    if not diff:
        ctx.console.print("[dim](no textual change)[/dim]")
        return
    text = Text()
    for line in diff[:max_lines]:
        if line.startswith("+") and not line.startswith("+++"):
            text.append(line + "\n", style="green")
        elif line.startswith("-") and not line.startswith("---"):
            text.append(line + "\n", style="red")
        elif line.startswith("@@"):
            text.append(line + "\n", style="cyan")
        else:
            text.append(line + "\n", style="dim")
    if len(diff) > max_lines:
        text.append(f"... ({len(diff) - max_lines} more diff lines)\n", style="dim")
    with ctx.permissions.io_lock:
        ctx.console.print(text)


def _read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = ctx.resolve(args["path"])
    if not path.is_file():
        return f"Error: no such file: {path}"
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = max(1, int(args.get("start_line", 1)))
    end = args.get("end_line")
    end = len(lines) if end is None else int(end)
    selected = lines[start - 1 : end]
    numbered = "\n".join(f"{i:>6}\t{ln}" for i, ln in enumerate(selected, start=start))
    return ctx.truncate(numbered or "(file is empty)")


_PLAN_BLOCK = (
    "Blocked: plan mode is read-only — no file changes allowed yet. Do NOT try to leave "
    "plan mode with other tools (e.g. set_model); only the user can, by approving your "
    "plan. Finish investigating, call present_plan ONCE, and wait for approval."
)


def _write_file(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    path = ctx.resolve(args["path"])
    content = args["content"]
    action = "Overwrite" if path.exists() else "Create"
    old = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    _show_diff(ctx, path, old, content)
    ok, reason = ctx.permissions.gate_path("write_file", path, f"{action} {path} ({len(content)} chars)")
    if not ok:
        return reason or "Denied: file was not written."
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {path}"


def _edit_file(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    path = ctx.resolve(args["path"])
    if not path.is_file():
        return f"Error: no such file: {path}"
    old = args["old_string"]
    new = args["new_string"]
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count == 0:
        return "Error: old_string not found in file. Read the file first to copy exact text."
    if count > 1 and not args.get("replace_all", False):
        return (
            f"Error: old_string is not unique ({count} matches). Provide more "
            "surrounding context, or set replace_all=true."
        )
    new_text = text.replace(old, new)
    _show_diff(ctx, path, text, new_text)
    ok, reason = ctx.permissions.gate_path("edit_file", path, f"Edit {path} ({count} replacement(s))")
    if not ok:
        return reason or "Denied: file was not edited."
    path.write_text(new_text, encoding="utf-8")
    return f"Edited {path} ({count} replacement(s))"


def _list_dir(args: dict[str, Any], ctx: ToolContext) -> str:
    path = ctx.resolve(args.get("path", "."))
    if not path.is_dir():
        return f"Error: not a directory: {path}"
    entries = []
    for child in sorted(path.iterdir()):
        suffix = "/" if child.is_dir() else ""
        entries.append(f"{child.name}{suffix}")
    return ctx.truncate("\n".join(entries) or "(empty directory)")


def _make_dir(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    path = ctx.resolve(args["path"])
    ok, reason = ctx.permissions.gate_path("make_dir", path, f"Create directory {path}")
    if not ok:
        return reason or "Denied."
    path.mkdir(parents=True, exist_ok=True)
    return f"Created directory {path}"


def _move_path(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    src = ctx.resolve(args["src"])
    dst = ctx.resolve(args["dst"])
    if not src.exists():
        return f"Error: source does not exist: {src}"
    ok, reason = ctx.permissions.gate_path("move_path", dst, f"Move {src} -> {dst}")
    if not ok:
        return reason or "Denied."
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return f"Moved {src} -> {dst}"


def _delete_path(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    path = ctx.resolve(args["path"])
    if not path.exists():
        return f"Error: does not exist: {path}"
    kind = "directory tree" if path.is_dir() else "file"
    ok, reason = ctx.permissions.gate_path("delete_path", path, f"DELETE {kind} {path}")
    if not ok:
        return reason or "Denied."
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return f"Deleted {path}"


TOOLS = [
    Tool(
        name="read_file",
        description="Read a UTF-8 text file. Returns line-numbered content. Use start_line/end_line for large files.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file (relative to the workspace, or absolute)."},
                "start_line": {"type": "integer", "description": "1-based first line to read. Optional."},
                "end_line": {"type": "integer", "description": "1-based last line to read. Optional."},
            },
            "required": ["path"],
        },
        run=_read_file,
    ),
    Tool(
        name="write_file",
        description="Create or overwrite a file with the given content. Subject to the active permission mode.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
        run=_write_file,
    ),
    Tool(
        name="edit_file",
        description="Replace an exact string in a file with a new string. old_string must match exactly and be unique unless replace_all is true.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string", "description": "Exact text to find."},
                "new_string": {"type": "string", "description": "Replacement text."},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence. Default false."},
            },
            "required": ["path", "old_string", "new_string"],
        },
        run=_edit_file,
    ),
    Tool(
        name="list_dir",
        description="List the entries of a directory (non-recursive). Directories end with '/'.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path. Defaults to the workspace root."},
            },
        },
        run=_list_dir,
    ),
    Tool(
        name="make_dir",
        description="Create a directory (and parents). Subject to the active permission mode.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        run=_make_dir,
    ),
    Tool(
        name="move_path",
        description="Move or rename a file or directory.",
        parameters={
            "type": "object",
            "properties": {"src": {"type": "string"}, "dst": {"type": "string"}},
            "required": ["src", "dst"],
        },
        run=_move_path,
    ),
    Tool(
        name="delete_path",
        description="Delete a file or directory tree. Destructive — always gated by permission, and blocked in plan mode.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        run=_delete_path,
    ),
]
