"""Jupyter notebook (.ipynb) cell-aware reading and editing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import Tool, ToolContext

_PLAN_BLOCK = "Blocked: plan mode is read-only — notebook edits are not allowed yet."


def _src_to_str(source: Any) -> str:
    return "".join(source) if isinstance(source, list) else (source or "")


def _str_to_src(text: str) -> list[str]:
    # nbformat stores source as a list of lines, each (except the last) ending in \n.
    lines = text.splitlines(keepends=True)
    return lines or [""]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _summarize_outputs(cell: dict) -> str:
    outs = cell.get("outputs") or []
    if not outs:
        return ""
    parts = []
    for o in outs:
        t = o.get("output_type")
        if t == "stream":
            parts.append(_src_to_str(o.get("text"))[:300])
        elif t in ("execute_result", "display_data"):
            data = o.get("data", {})
            parts.append(_src_to_str(data.get("text/plain", ""))[:300] or f"<{', '.join(data)}>")
        elif t == "error":
            parts.append(f"{o.get('ename')}: {o.get('evalue')}")
    return " | ".join(p for p in parts if p)


def _read_notebook(args: dict[str, Any], ctx: ToolContext) -> str:
    path = ctx.resolve(args["path"])
    if not path.is_file():
        return f"Error: no such file: {path}"
    try:
        nb = _load(path)
    except json.JSONDecodeError as exc:
        return f"Error: not a valid .ipynb (JSON): {exc}"
    cells = nb.get("cells", [])
    blocks = [f"Notebook {path} — {len(cells)} cells (nbformat {nb.get('nbformat', '?')})"]
    for i, cell in enumerate(cells):
        src = _src_to_str(cell.get("source"))
        header = f"[{i}] {cell.get('cell_type', '?')}"
        out = _summarize_outputs(cell)
        body = src if len(src) <= 1500 else src[:1500] + " …"
        block = f"{header}\n{body}"
        if out:
            block += f"\n  ↳ output: {out}"
        blocks.append(block)
    return ctx.truncate("\n\n".join(blocks))


def _edit_notebook(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.permissions.plan_mode:
        return _PLAN_BLOCK
    path = ctx.resolve(args["path"])
    if not path.is_file():
        return f"Error: no such file: {path}"
    mode = args.get("mode", "replace")
    if mode not in ("replace", "insert", "delete"):
        return "Error: mode must be 'replace', 'insert', or 'delete'."
    try:
        nb = _load(path)
    except json.JSONDecodeError as exc:
        return f"Error: not a valid .ipynb (JSON): {exc}"
    cells = nb.get("cells", [])
    try:
        idx = int(args["cell"])
    except (KeyError, ValueError, TypeError):
        return "Error: 'cell' (integer index) is required."

    ok, reason = ctx.permissions.gate_path("edit_notebook", path, f"{mode} cell {idx} in {path}")
    if not ok:
        return reason or "Denied."

    if mode == "delete":
        if not 0 <= idx < len(cells):
            return f"Error: cell index {idx} out of range (0..{len(cells) - 1})."
        cells.pop(idx)
        result = f"Deleted cell {idx}."
    elif mode == "insert":
        if not 0 <= idx <= len(cells):
            return f"Error: insert index {idx} out of range (0..{len(cells)})."
        cell_type = args.get("cell_type", "code")
        cell: dict[str, Any] = {"cell_type": cell_type, "metadata": {}, "source": _str_to_src(args.get("source", ""))}
        if cell_type == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cells.insert(idx, cell)
        result = f"Inserted {cell_type} cell at {idx}."
    else:  # replace
        if not 0 <= idx < len(cells):
            return f"Error: cell index {idx} out of range (0..{len(cells) - 1})."
        if "source" not in args:
            return "Error: 'source' is required for replace."
        cells[idx]["source"] = _str_to_src(args["source"])
        if cells[idx].get("cell_type") == "code":
            cells[idx]["outputs"] = []
            cells[idx]["execution_count"] = None
        result = f"Replaced cell {idx}."

    nb["cells"] = cells
    ctx.snapshot(path)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


TOOLS = [
    Tool(
        name="read_notebook",
        description="Read a Jupyter .ipynb notebook as indexed cells (with a summary of each cell's outputs).",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        run=_read_notebook,
    ),
    Tool(
        name="edit_notebook",
        description=(
            "Edit a Jupyter notebook cell by index. mode='replace' (needs source), "
            "'insert' (needs source, optional cell_type code/markdown), or 'delete'. "
            "Editing a code cell clears its outputs. Gated like other file writes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "cell": {"type": "integer", "description": "0-based cell index."},
                "mode": {"type": "string", "enum": ["replace", "insert", "delete"]},
                "source": {"type": "string", "description": "New cell source (replace/insert)."},
                "cell_type": {"type": "string", "enum": ["code", "markdown"], "description": "For insert. Default code."},
            },
            "required": ["path", "cell", "mode"],
        },
        run=_edit_notebook,
    ),
]
