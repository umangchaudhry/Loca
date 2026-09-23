"""Where work has happened before, and where it could happen next.

Loca already records everything needed for a "recent projects" list: every
autosave snapshot stores the workspace it belongs to, under a directory keyed by
a hash of that path. So this module reads the session store rather than keeping a
second list of its own, which would drift the moment the CLI was used instead.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from localagent import session as sessions

# Folders under $HOME worth offering as starting points, if they exist. Ordered
# by how likely they are to hold code.
_LIKELY = ("Developer", "Projects", "Code", "src", "repos", "Documents", "Desktop", "Downloads")

# Never walk into these when browsing: huge, uninteresting, or both.
_SKIP_DIRS = {
    "node_modules", "__pycache__", ".git", ".venv", "venv", ".tox", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", "dist", "build", ".next", "target", "Library",
}


def scratch_dir(create: bool = True) -> Path:
    """The workspace for a chat that isn't about a particular project.

    A real directory rather than a temp one: a quick question often turns into a
    scratch script, and losing it on exit would be its own bug report."""
    path = Path(os.environ.get("LOCA_SCRATCH_DIR") or Path.home() / ".loca" / "scratch")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _preview(data: dict[str, Any]) -> str:
    return sessions._first_user_text(data.get("messages") or [])[:90]


def project_tree(limit: int = 30, include_missing: bool = False) -> list[dict[str, Any]]:
    """Folders worked in before, newest first, each with its conversations.

    One pass over the session store: every snapshot names its workspace, so
    grouping them by that is what turns a flat list of saves into projects.

    Folders that no longer exist are left out by default. They cannot be opened,
    and a sidebar of struck-through names from months ago is clutter, not
    history."""
    base = sessions.sessions_dir()
    groups: dict[str, dict[str, Any]] = {}
    for snapshot in list(base.glob("p-*/*.json")) + list(base.glob("*.json")):
        data = _read(snapshot)
        if not data:
            continue
        workspace = data.get("workspace")
        if not workspace:
            continue
        try:
            mtime = snapshot.stat().st_mtime
        except OSError:
            continue
        autosave = snapshot.name == sessions.AUTOSAVE_NAME
        entry = {
            "fingerprint": _fingerprint(data),
            "name": "last session" if autosave else snapshot.stem,
            "path": str(snapshot),
            "autosave": autosave,
            "saved_at": data.get("saved_at", ""),
            "messages": len(data.get("messages") or []),
            "preview": _preview(data),
            "mtime": mtime,
        }
        path = Path(workspace)
        group = groups.setdefault(workspace, {
            "path": workspace,
            "name": path.name or workspace,
            "parent": str(path.parent),
            "exists": path.is_dir(),
            "scratch": workspace == str(scratch_dir(create=False)),
            "mtime": 0.0,
            "conversations": [],
        })
        group["conversations"].append(entry)
        if mtime > group["mtime"]:
            group.update(mtime=mtime, saved_at=entry["saved_at"], preview=entry["preview"])

    for group in groups.values():
        group["conversations"].sort(key=lambda c: (-c["mtime"], not c["autosave"]))
        # Archiving copies the autosave, so for a while the same conversation is
        # on disk twice. It is one conversation; show it once, preferring the
        # autosave entry because that is the one a live session is still writing.
        seen: set[str] = set()
        unique = []
        for conv in group["conversations"]:
            if conv["fingerprint"] in seen:
                continue
            seen.add(conv["fingerprint"])
            unique.append(conv)
        group["conversations"] = unique
        group["messages"] = unique[0]["messages"]
    found = [g for g in groups.values() if include_missing or g["exists"]]
    return sorted(found, key=lambda g: g["mtime"], reverse=True)[:limit]


def archive_autosave(
    workspace: Path | str, skip_if_same_as: Path | str | None = None
) -> Path | None:
    """Keep the conversation a new one is about to overwrite.

    Loca autosaves one file per project, so a second conversation in the same
    folder would erase the first — and a chat history that only ever holds the
    last chat is not a history. Copying the snapshot under a timestamped name
    before the new session starts is what makes the list grow."""
    path = sessions.project_dir(workspace, create=False) / sessions.AUTOSAVE_NAME
    if not path.is_file():
        return None
    data = _read(path)
    if not data or len(data.get("messages") or []) <= 1:
        return None
    if skip_if_same_as is not None:
        # Re-opening the conversation that is already live would otherwise
        # archive a copy of itself on every click.
        other = _read(Path(skip_if_same_as))
        if other and _same(other, data):
            return None
    try:
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(path.stat().st_mtime))
        target = path.with_name(f"chat-{stamp}.json")
        if not target.exists():
            shutil.copy2(path, target)
        return target
    except OSError:
        return None


def recent_projects(limit: int = 12) -> list[dict[str, Any]]:
    """The project list without its conversations (for compact callers)."""
    return [
        {k: v for k, v in group.items() if k != "conversations"}
        for group in project_tree(limit)
    ]


def conversations(workspace: Path | str) -> list[dict[str, Any]]:
    """Resumable conversations for one workspace, as JSON."""
    out = []
    for entry in sessions.entries(workspace):
        out.append({
            "name": entry["name"],
            "path": str(entry["path"]),
            "saved_at": entry["saved_at"],
            "messages": entry["messages"],
            "preview": entry["preview"],
            "mtime": entry["mtime"],
        })
    return out


def roots() -> list[dict[str, str]]:
    """Starting points for the folder picker."""
    home = Path.home()
    out = [{"name": "Home", "path": str(home)}]
    for name in _LIKELY:
        candidate = home / name
        if candidate.is_dir():
            out.append({"name": name, "path": str(candidate)})
    return out


def browse(path: Path | str | None = None, files: bool = False) -> dict[str, Any]:
    """One directory's sub-folders — and, for the attach picker, its files.

    The browser cannot hand back a real filesystem path from a file input, so the
    picking happens here instead."""
    target = Path(path).expanduser() if path else Path.home()
    try:
        target = target.resolve()
    except OSError:
        target = Path.home()
    if not target.is_dir():
        target = target.parent if target.parent.is_dir() else Path.home()

    dirs: list[dict[str, Any]] = []
    found: list[dict[str, Any]] = []
    error = ""
    try:
        for child in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if child.name.startswith(".") or child.name in _SKIP_DIRS:
                continue
            if child.is_dir():
                dirs.append({
                    "name": child.name,
                    "path": str(child),
                    "git": (child / ".git").exists(),
                })
            elif files and child.is_file():
                found.append(_file_entry(child, str(child)))
    except PermissionError:
        error = "No permission to list this folder."
    except OSError as exc:
        error = f"Could not list this folder: {exc}"

    payload = {
        "path": str(target),
        "parent": str(target.parent) if target.parent != target else "",
        "name": target.name or str(target),
        "git": (target / ".git").exists(),
        "dirs": dirs[:400],
        "error": error,
    }
    if files:
        payload["files"] = found[:400]
    return payload


# ── attaching files ─────────────────────────────────────────────────────────
# A message attaches a file by mentioning it — ``@src/app.py`` — which the CLI
# expands before the turn runs (localagent.mentions). The UI only has to help
# find the path: this is the search behind the ``@`` completion and the picker.

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
_WALK_CAP = 25_000  # files; past this a tree is a build output, not a project
_CACHE_TTL = 4.0  # seconds; a keystroke every 80ms must not walk the tree each time
_tree_cache: dict[str, tuple[float, list[tuple[str, str, bool, int]]]] = {}


def _file_entry(path: Path, shown: str, is_dir: bool = False, size: int = -1) -> dict[str, Any]:
    if size < 0 and not is_dir:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
    return {
        "path": shown,
        "name": path.name,
        "dir": is_dir,
        "size": 0 if is_dir else size,
        "kind": "dir" if is_dir else "image" if path.suffix.lower() in _IMAGE_SUFFIXES else "file",
    }


def _walk(base: Path) -> list[tuple[str, str, bool, int]]:
    """Every (relative path, lowercase, is_dir, size) under ``base``, briefly cached.

    Hidden entries and the usual dependency/build folders are left out — the
    same noise the CLI's own file search skips."""
    key = str(base)
    now = time.monotonic()
    hit = _tree_cache.get(key)
    if hit and now - hit[0] < _CACHE_TTL:
        return hit[1]
    out: list[tuple[str, str, bool, int]] = []
    count = 0
    for root, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in _SKIP_DIRS
        )
        rel_root = os.path.relpath(root, base)
        rel_root = "" if rel_root == "." else rel_root + "/"
        for d in dirnames:
            rel = rel_root + d
            out.append((rel, rel.lower(), True, 0))
        for f in sorted(filenames):
            if f.startswith("."):
                continue
            rel = rel_root + f
            try:
                size = os.stat(os.path.join(root, f)).st_size
            except OSError:
                size = 0
            out.append((rel, rel.lower(), False, size))
            count += 1
            if count >= _WALK_CAP:
                break
        if count >= _WALK_CAP:
            break
    _tree_cache[key] = (now, out)
    return out


def _subsequence(needle: str, hay: str) -> bool:
    it = iter(hay)
    return all(ch in it for ch in needle)


def _rank(query: str, rel_lower: str) -> int | None:
    """Lower is better; None means no match. Names beat paths, prefixes beat
    substrings, and a scattered subsequence is the last resort."""
    name = rel_lower.rsplit("/", 1)[-1]
    if name == query:
        return 0
    if name.startswith(query):
        return 1
    if rel_lower.startswith(query):
        return 2
    if query in name:
        return 3
    if query in rel_lower:
        return 4
    if len(query) >= 2 and _subsequence(query, rel_lower):
        return 5
    return None


def _browse_absolute(query: str, limit: int) -> list[dict[str, Any]]:
    """Complete a path typed from the root or ``~``: list the folder it names,
    narrowed by whatever comes after its last slash."""
    raw = Path(query).expanduser()
    if query.endswith("/"):
        folder, partial = raw, ""
    else:
        folder, partial = raw.parent, raw.name.lower()
    try:
        children = sorted(os.scandir(folder), key=lambda e: (not e.is_dir(), e.name.lower()))
    except OSError:
        return []
    out = []
    for entry in children:
        if entry.name.startswith(".") and not partial.startswith("."):
            continue
        if entry.name in _SKIP_DIRS and not partial:
            continue  # same noise the workspace walk leaves out, until it is typed for
        if not entry.name.lower().startswith(partial):
            continue
        is_dir = entry.is_dir()
        shown = str(Path(entry.path))
        if query.startswith("~"):
            # Keep the form the user typed: they see ~/…, so the mention is ~/….
            shown = "~/" + str(Path(entry.path).relative_to(Path.home()))
        out.append(_file_entry(Path(entry.path), shown, is_dir))
        if len(out) >= limit:
            break
    return out


def files(base: Path | str, query: str = "", limit: int = 40) -> dict[str, Any]:
    """Candidates for an ``@`` mention.

    A relative query searches the workspace tree, ranked so the file you mean
    comes first; a query starting with ``/`` or ``~`` browses that folder
    instead, so a file anywhere on disk can be pointed at."""
    base = Path(base)
    query = (query or "").strip().lstrip("@")
    if query.startswith(("/", "~")):
        return {"base": str(base), "items": _browse_absolute(query, limit), "scope": "absolute"}
    q = query.lower()
    entries = _walk(base) if base.is_dir() else []
    if not q:
        # Nothing typed yet: the top level, folders first, as a place to start.
        top = [e for e in entries if "/" not in e[0]]
        top.sort(key=lambda e: (not e[2], e[1]))
        items = top[:limit]
    else:
        ranked = []
        for rel, low, is_dir, size in entries:
            rank = _rank(q, low)
            if rank is not None:
                ranked.append((rank, len(rel), low, rel, is_dir, size))
        ranked.sort()
        items = [(rel, low, is_dir, size) for _, _, _, rel, is_dir, size in ranked[:limit]]
    return {
        "base": str(base),
        "scope": "workspace",
        "items": [
            _file_entry(base / rel, rel, is_dir, size) for rel, _, is_dir, size in items
        ],
    }


def snapshot_tier(path: Path | str) -> str | None:
    """The model tier a saved conversation was last using."""
    data = _read(Path(path))
    tier = (data or {}).get("tier")
    return str(tier) if tier else None


def _fingerprint(data: dict[str, Any]) -> str:
    """Identify a conversation by what it says, not by when it was written.

    The autosave stamps a new ``saved_at`` every turn, so a copy of it is only
    ever equal to the original for a moment — the timestamp made two files of one
    conversation look like two conversations."""
    try:
        blob = json.dumps(data.get("messages") or [], sort_keys=True)[:500_000]
    except Exception:
        blob = repr(data.get("messages"))[:500_000]
    return hashlib.sha1(blob.encode("utf-8", "replace")).hexdigest()


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return _fingerprint(a) == _fingerprint(b)


def _inside_store(path: Path) -> bool:
    """True if ``path`` is a file in Loca's session store.

    Deleting is driven from a browser, so the path it names is checked against
    the one directory this is ever allowed to touch."""
    base = sessions.sessions_dir().resolve()
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return resolved.is_file() and resolved.is_relative_to(base) and resolved.suffix == ".json"


def forget_conversation(path: Path | str) -> bool:
    """Delete one saved conversation — every copy of it.

    Archiving copies the autosave, and the sidebar folds the copies into one
    row. Deleting only the file that row happened to name left the other copy
    behind, so the conversation came back the moment the list refreshed."""
    target = Path(path)
    if not _inside_store(target):
        return False
    data = _read(target)
    try:
        target.unlink()
    except OSError:
        return False
    if data:
        mark = _fingerprint(data)
        for sibling in target.parent.glob("*.json"):
            other = _read(sibling)
            if (
                other
                and other.get("workspace") == data.get("workspace")
                and _fingerprint(other) == mark
                and _inside_store(sibling)
            ):
                try:
                    sibling.unlink()
                except OSError:
                    pass
    return True


def forget_project(workspace: Path | str) -> int:
    """Delete every saved conversation for one workspace.

    The session store is the only record a project exists, so forgetting it is
    the same act as deleting its conversations. The folder itself is untouched."""
    wanted = str(workspace)
    base = sessions.sessions_dir()
    removed = 0
    for snapshot in list(base.glob("p-*/*.json")) + list(base.glob("*.json")):
        data = _read(snapshot)
        if not data or data.get("workspace") != wanted:
            continue
        if forget_conversation(snapshot):
            removed += 1
    return removed
