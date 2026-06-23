"""Hierarchical, importable project memory.

Loads memory from (most general first, most specific last):

1. User-global ``~/.loca/AGENTS.md``
2. Each ancestor directory's memory file, from the filesystem root down to the
   workspace (so a nested project's notes override the parent's)

Within any memory file, a line beginning with ``@path`` imports another file's
contents in place (relative to the importing file), recursively, with a depth
limit and cycle guard — like Claude Code's ``@`` imports.
"""

from __future__ import annotations

from pathlib import Path

USER_MEMORY = Path.home() / ".loca" / "AGENTS.md"
_MAX_IMPORT_DEPTH = 5
_MAX_FILE = 50_000
_MAX_LEVELS = 25


def _process_imports(text: str, base_dir: Path, seen: set[Path], depth: int) -> str:
    if depth > _MAX_IMPORT_DEPTH:
        return text
    out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("@") and not s.startswith("@@"):
            token = s[1:].strip()
            p = Path(token).expanduser()
            if not p.is_absolute():
                p = base_dir / token
            rp = _safe_resolve(p)
            if p.is_file() and rp not in seen:
                seen.add(rp)
                sub = p.read_text(encoding="utf-8", errors="replace")[:_MAX_FILE]
                out.append(_process_imports(sub, p.parent, seen, depth + 1))
                continue
        out.append(line)
    return "\n".join(out)


def _safe_resolve(p: Path) -> Path:
    try:
        return p.resolve()
    except OSError:
        return p


def _ancestor_memory_files(workspace: Path, memory_file: str) -> list[Path]:
    chain: list[Path] = []
    cur = workspace
    for _ in range(_MAX_LEVELS):
        chain.append(cur)
        if cur == cur.parent:
            break
        cur = cur.parent
    files = []
    for d in reversed(chain):  # root -> workspace (specific last)
        f = d / memory_file
        if f.is_file():
            files.append(f)
    return files


def load_memory_blocks(workspace: str | Path, memory_file: str) -> list[tuple[Path, str]]:
    """Return [(path, processed_text)] for every applicable memory file."""
    ws = Path(workspace).expanduser().resolve()
    seen: set[Path] = set()
    blocks: list[tuple[Path, str]] = []
    candidates: list[Path] = []
    if USER_MEMORY.is_file():
        candidates.append(USER_MEMORY)
    candidates += _ancestor_memory_files(ws, memory_file)

    for f in candidates:
        rp = _safe_resolve(f)
        if rp in seen:
            continue
        seen.add(rp)
        text = f.read_text(encoding="utf-8", errors="replace")[:_MAX_FILE]
        text = _process_imports(text, f.parent, seen, 1).strip()
        if text:
            blocks.append((f, text))
    return blocks


def load_memory(workspace: str | Path, memory_file: str) -> str:
    blocks = load_memory_blocks(workspace, memory_file)
    return "\n\n".join(f"--- from {path} ---\n{text}" for path, text in blocks)
