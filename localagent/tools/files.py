"""File-system tools: read, write, edit, list, make/move/delete."""

from __future__ import annotations

import base64
import difflib
import re
import shutil
from pathlib import Path
from typing import Any

from rich.text import Text

from .base import Tool, ToolContext

# Image types Loca can hand to a vision-capable model (same set as @mentions).
_IMAGE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
}


def _human_size(num: int) -> str:
    size = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}GB"


def _read_first_msg(path: Path, reason: str = "never read") -> str:
    why = {
        "never read": f"you have not read {path} in this session",
        "changed on disk since you read it": (
            f"{path} changed on disk after you read it — someone else (probably the user) "
            "edited it, so your copy is stale"
        ),
        "only partly read": (
            f"you only saw part of {path}, so overwriting it would delete the part you "
            "never saw"
        ),
    }.get(reason, reason)
    return (
        f"Blocked: {why}. Call read_file on it first so your change is grounded in the "
        "file's actual current contents, then retry. (Disable this guard with "
        "require_read_before_edit = false if you must.)"
    )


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


def _looks_binary(path: Path) -> bool:
    """A NUL byte in the first 8 KB is the usual heuristic for "not text"."""
    try:
        with path.open("rb") as fh:
            return b"\x00" in fh.read(8192)
    except OSError:
        return False


def _read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = ctx.resolve(args["path"])
    if not path.is_file():
        return f"Error: no such file: {path}"
    ok, reason = ctx.permissions.gate_read("read_file", path)
    if not ok:
        return reason or "Denied: file was not read."
    suffix = path.suffix.lower()
    if suffix in _IMAGE_MIME:
        return _read_image(path, ctx, suffix)
    if suffix == ".pdf":
        return _read_pdf(path, ctx)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = max(1, int(args.get("start_line", 1)))
    end = args.get("end_line")
    end = len(lines) if end is None else int(end)
    if lines and start > len(lines):
        # Reporting "(file is empty)" here was actively misleading, and it also marked
        # the file as fully seen — which then authorized overwriting content the model
        # had never been shown.
        return (
            f"Error: start_line {start} is past the end of {path} ({len(lines)} lines). "
            f"Use start_line between 1 and {len(lines)}."
        )
    selected = lines[start - 1 : end]
    numbered = "\n".join(f"{i:>6}\t{ln}" for i, ln in enumerate(selected, start=start))
    body = numbered or "(file is empty)"
    out = ctx.truncate(body)
    clipped = out != body
    # "Fully seen" only if the whole file was shown: the entire line range AND nothing
    # clipped by the output limit. Anything less must not license a blind overwrite.
    whole = start == 1 and end >= len(lines) and not clipped
    ctx.mark_seen(path, full=whole)
    if lines and not whole:
        out += (
            f"\n\n[showed lines {start}-{min(end, len(lines))} of {len(lines)}"
            + (" (clipped by the output limit)" if clipped else "")
            + "; call read_file again with start_line to see the rest]"
        )
    return out


def _vision_destination(ctx: ToolContext, current_tier: str) -> str | None:
    """The tier that can view images: a configured `vision_tier`, or the current
    tier if it's a local vision model (has an `mmproj`). None if neither applies."""
    core = ctx.core
    if core is None:
        return None
    models = core.models
    vt = ctx.config.vision_tier
    if vt and models.has_tier(vt):
        return vt
    try:
        spec = models.spec(current_tier)
    except Exception:
        return None
    return current_tier if getattr(spec, "mmproj", "") else None


def _read_image(path: Path, ctx: ToolContext, suffix: str) -> str:
    """Load an image into the conversation so a vision model can see it. Routes to
    the vision tier when needed; if no vision model is available, says so plainly."""
    size = _human_size(path.stat().st_size)
    core = ctx.core
    runner = getattr(core._tls, "runner", None) if core is not None else None
    current_tier = runner.tier if runner is not None else (core.models.default_tier() if core else "")
    dest = _vision_destination(ctx, current_tier)
    if dest is None:
        return (
            f"{path} is an image ({suffix.lstrip('.')}, {size}), which needs a "
            "vision-capable model to view. None is configured — set a tier's `mmproj` "
            "(local) or a `vision_tier` in loca.toml. Not loaded."
        )
    if runner is None:
        return f"{path} is an image ({size}); no active session to display it in."
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    part = {"type": "image_url", "image_url": {"url": f"data:{_IMAGE_MIME[suffix]};base64,{b64}"}}
    switch = dest if dest != current_tier else None
    core.note_image(part, switch)
    # Seen as pixels, not as text: never enough to justify overwriting the file.
    ctx.mark_seen(path, full=False)
    extra = f" Routing to vision tier '{dest}' to view it." if switch else ""
    return f"Loaded image {path} ({size}) — shown below for you to view.{extra}"


def _read_pdf(path: Path, ctx: ToolContext) -> str:
    """Extract a PDF's text, page by page. Needs an optional PDF library."""
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # older package name
        except ImportError:
            return (
                f"{path} is a PDF, but no PDF library is installed. Run "
                "`pip install pypdf` to read PDFs, or convert it to text first."
            )
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        return f"Error reading PDF {path}: {type(exc).__name__}: {exc}"
    pages = reader.pages
    blocks = [f"PDF {path} — {len(pages)} page(s)"]
    for i, page in enumerate(pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception as exc:
            text = f"(could not extract page {i}: {exc})"
        blocks.append(f"--- page {i} ---\n{text or '(no extractable text)'}")
    ctx.mark_seen(path, full=False)  # extracted text, not the PDF's bytes
    return ctx.truncate("\n\n".join(blocks))


_PLAN_BLOCK = (
    "Blocked: plan mode is read-only. Blocked here: write_file, edit_file, make_dir, "
    "move_path, delete_path, edit_notebook, run_background, non-read-only run_shell, and "
    "MCP tools that can change external state. Still available: read_file, grep, glob, "
    "list_dir, read_notebook, and read-only shell (ls, cat, git status/log/diff/show). "
    "Do NOT try to leave plan mode with other tools (e.g. set_model); only the user can, "
    "by approving your plan. Finish investigating, call present_plan ONCE, and wait."
)


def _write_file(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    path = ctx.resolve(args["path"])
    content = args["content"]
    append = bool(args.get("append")) and path.is_file()
    # Overwriting an existing file you never read can clobber content you only
    # imagined. Require having seen the WHOLE current file first (new files are fine,
    # and appending never destroys existing bytes — it's how large files get written
    # in parts).
    if path.is_file() and not append and ctx.config.require_read_before_edit:
        if not ctx.is_seen(path, require_full=True):
            return _read_first_msg(path, ctx.seen_reason(path, require_full=True))
    action = "Append to" if append else ("Overwrite" if path.exists() else "Create")

    if append:
        # Append as BYTES. Reading the file back as text with errors="replace" and
        # rewriting the whole thing silently rewrote every undecodable byte as U+FFFD
        # and normalized line endings — corrupting the file this path exists to grow.
        if _looks_binary(path):
            return (
                f"Error: {path} looks like a binary file — appending text would corrupt "
                "it. Write to a different path."
            )
        _show_diff(ctx, path, "", content)
        ok, reason = ctx.permissions.gate_path(
            "write_file", path, f"{action} {path} ({len(content)} chars)"
        )
        if not ok:
            return reason or "Denied: file was not written."
        ctx.snapshot(path)
        with path.open("ab") as fh:
            fh.write(content.encode("utf-8"))
        # An appended-to file has NOT been fully seen (the model never read the head),
        # so it must not become overwritable on the strength of this call.
        ctx.mark_seen(path, full=False)
        return f"Appended {len(content)} chars to {path}"

    old = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    _show_diff(ctx, path, old, content)
    ok, reason = ctx.permissions.gate_path("write_file", path, f"{action} {path} ({len(content)} chars)")
    if not ok:
        return reason or "Denied: file was not written."
    ctx.snapshot(path)  # records "did not exist" for a new file, so undo removes it
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    ctx.mark_seen(path)  # the model now knows this file's contents exactly
    return f"Wrote {len(content)} chars to {path}"


def _edit_file(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    path = ctx.resolve(args["path"])
    if not path.is_file():
        return f"Error: no such file: {path}"
    # A partial read is fine here (old_string is matched against the real bytes), but
    # a file that changed under us is not — the model's picture is stale.
    if ctx.config.require_read_before_edit and not ctx.is_seen(path):
        return _read_first_msg(path, ctx.seen_reason(path))
    old = args["old_string"]
    new = args["new_string"]
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count == 0:
        # Weak models read "not found" as a refusal: in one recorded session the model
        # concluded "the edit was denied by the permission layer", announced that to
        # the user, and rewrote the file with `sed -i` through run_shell instead. Say
        # plainly that nothing was blocked, and say what actually differs.
        hint = ""
        stripped = old.strip()
        if stripped and stripped in text:
            hint = (
                " The text IS present, but your old_string's leading or trailing "
                "whitespace differs — copy the line exactly, including its indentation."
            )
        elif stripped and re.sub(r"\s+", " ", stripped) in re.sub(r"\s+", " ", text):
            hint = (
                " A whitespace-normalized version of it is present — your line breaks "
                "or indentation do not match the file."
            )
        return (
            f"Error: old_string was NOT FOUND in {path}. Nothing was blocked and this "
            f"is not a permission problem — the text does not match the file's current "
            f"contents.{hint} Call read_file on it, copy the exact text (without "
            "read_file's line-number prefix), and retry."
        )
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
    was_full = ctx.seen_full(path)
    ctx.snapshot(path)
    path.write_text(new_text, encoding="utf-8")
    # Re-stamp so the edit itself doesn't read as "changed on disk", but an edit
    # reveals nothing new: a file only partly read stays partly read.
    ctx.mark_seen(path, full=was_full)
    return f"Edited {path} ({count} replacement(s))"


def _list_dir(args: dict[str, Any], ctx: ToolContext) -> str:
    path = ctx.resolve(args.get("path", "."))
    if not path.is_dir():
        return f"Error: not a directory: {path}"
    ok, reason = ctx.permissions.gate_read("list_dir", path)
    if not ok:
        return reason or "Denied: directory was not listed."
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
    ctx.snapshot_new_dir(path)
    path.mkdir(parents=True, exist_ok=True)
    return f"Created directory {path}"


def _move_path(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    src = ctx.resolve(args["src"])
    dst = ctx.resolve(args["dst"])
    if not src.exists():
        return f"Error: source does not exist: {src}"
    action = f"Move {src} -> {dst}" + (" (overwrites the destination)" if dst.exists() else "")
    ok, reason = ctx.permissions.gate_move(src, dst, action)
    if not ok:
        return reason or "Denied."
    was_full = ctx.seen_full(src)
    seen = ctx.is_seen(src)
    # Both ends: the source disappears and the destination may be overwritten.
    ctx.snapshot(src)
    ctx.mark_deleted(src)
    ctx.snapshot(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    # Carry the grounding state across the rename, and drop it for the old path:
    # otherwise moving a file onto a never-read path laundered away the
    # read-before-edit guard for the destination.
    ctx.forget_seen(src)
    if seen:
        ctx.mark_seen(dst, full=was_full)
    return f"Moved {src} -> {dst}"


def _delete_path(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    path = ctx.resolve(args["path"])
    if not path.exists():
        return f"Error: does not exist: {path}"
    kind = "directory tree" if path.is_dir() else "file"
    # force_ask: deletion is the one action no mode performs silently — the tool has
    # always advertised "always gated by permission", but auto/allowlist skipped it.
    ok, reason = ctx.permissions.gate_path(
        "delete_path", path, f"DELETE {kind} {path}", force_ask=True
    )
    if not ok:
        return reason or "Denied."
    ctx.snapshot(path)  # a directory is copied whole; /undo puts the tree back
    ctx.mark_deleted(path)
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
        description=(
            "Create or overwrite a file with the given content. Set append=true to add to "
            "the end of an existing file instead — write large files in parts this way. "
            "Subject to the active permission mode."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "append": {
                    "type": "boolean",
                    "description": "Append to an existing file instead of overwriting. Default false.",
                },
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
