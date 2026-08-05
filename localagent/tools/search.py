"""Search tools: glob (find files by pattern) and grep (search file contents)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from .base import Tool, ToolContext

# Directories that are noise for code search.
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache",
    ".ruff_cache", ".pytest_cache", "dist", "build", ".idea", ".tox",
}


def _skipped(path: Path, base: Path) -> bool:
    try:
        rel_parts = path.relative_to(base).parts
    except ValueError:
        rel_parts = path.parts
    return any(part in SKIP_DIRS for part in rel_parts)


def _iter_files(base: Path, pattern: str) -> Iterable[Path]:
    for p in base.glob(pattern):
        if p.is_file() and not _skipped(p, base):
            yield p


def _glob(args: dict[str, Any], ctx: ToolContext) -> str:
    pattern = args["pattern"]
    base = ctx.resolve(args.get("path", "."))
    if not base.is_dir():
        return f"Error: not a directory: {base}"
    ok, reason = ctx.permissions.gate_read("glob", base)
    if not ok:
        return reason or "Denied: directory was not searched."
    matches = sorted(str(p.relative_to(base)) for p in _iter_files(base, pattern))
    limit = int(args.get("max_results", 500))
    shown = matches[:limit]
    out = "\n".join(shown)
    if len(matches) > limit:
        out += f"\n... ({len(matches) - limit} more)"
    return ctx.truncate(out or "(no matching files)")


def _grep(args: dict[str, Any], ctx: ToolContext) -> str:
    flags = re.IGNORECASE if args.get("ignore_case") else 0
    try:
        pat = re.compile(args["pattern"], flags)
    except re.error as exc:
        return f"Error: invalid regex: {exc}"

    base = ctx.resolve(args.get("path", "."))
    file_glob = args.get("glob", "**/*")
    max_results = int(args.get("max_results", 200))

    ok, reason = ctx.permissions.gate_read("grep", base)
    if not ok:
        return reason or "Denied: path was not searched."
    if base.is_file():
        files: Iterable[Path] = [base]
        root = base.parent
    elif base.is_dir():
        files = _iter_files(base, file_glob)
        root = base
    else:
        return f"Error: no such path: {base}"

    out: list[str] = []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except (OSError, ValueError):
            continue
        for i, line in enumerate(text.splitlines(), start=1):
            if pat.search(line):
                try:
                    label = f.relative_to(root)
                except ValueError:
                    label = f.name
                out.append(f"{label}:{i}: {line.strip()[:200]}")
                if len(out) >= max_results:
                    return ctx.truncate("\n".join(out) + f"\n... (stopped at {max_results} matches)")
    return ctx.truncate("\n".join(out) or "(no matches)")


TOOLS = [
    Tool(
        name="glob",
        description="Find files matching a glob pattern (e.g. '**/*.py', 'src/**/*.ts'). Skips .git, node_modules, venvs, etc.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern, '**' allowed for recursion."},
                "path": {"type": "string", "description": "Base directory. Defaults to the workspace."},
                "max_results": {"type": "integer", "description": "Default 500."},
            },
            "required": ["pattern"],
        },
        run=_glob,
    ),
    Tool(
        name="grep",
        description="Search file contents for a regex and return file:line: match lines. Filter files with 'glob'. Skips noise dirs.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Python regular expression."},
                "path": {"type": "string", "description": "File or directory to search. Defaults to the workspace."},
                "glob": {"type": "string", "description": "File glob to restrict the search, e.g. '**/*.py'. Default '**/*'."},
                "ignore_case": {"type": "boolean", "description": "Case-insensitive match."},
                "max_results": {"type": "integer", "description": "Default 200."},
            },
            "required": ["pattern"],
        },
        run=_grep,
    ),
]
