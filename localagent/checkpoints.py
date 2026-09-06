"""Per-turn file checkpoints, so a bad edit can be taken back.

A weaker local model gets things wrong more often than a frontier one, and until now
the only way back from a bad edit was git — which does not help with uncommitted
work, and is exactly the state a session is usually in. Every turn that touches files
now opens a checkpoint: the previous contents of each path are copied aside BEFORE the
first change to it, and ``/undo`` puts them back.

Design notes:

* **Copy-before-write, once per path per turn.** The first change to a path records
  what was there; later changes in the same turn do not, so a checkpoint holds the
  state as it was when the turn began, not an intermediate one.
* **Bytes, not text.** Snapshots are byte copies (``shutil.copy2``), so a binary file
  or an unusual encoding round-trips exactly.
* **Undo is sequential.** Rewinding to before turn N restores N and everything after
  it, newest first. Restoring N alone would leave later edits to other files in place
  and produce a tree that never existed.
* **File tools only.** ``run_shell`` can write anything (``sed -i``, ``>``, a build
  step) and is not tracked. ``/undo`` says so rather than implying more coverage
  than it has.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# What happened to a path in a turn. The kind determines how it is undone.
MODIFIED = "modified"      # existed with different contents -> write the copy back
CREATED = "created"        # did not exist -> delete it
DELETED = "deleted"        # existed, was removed -> write the copy back
DIR_CREATED = "dir_created"  # directory we made -> remove it if still empty
DIR_DELETED = "dir_deleted"  # directory tree removed -> copy the tree back

MANIFEST = "manifest.json"


@dataclass
class Entry:
    kind: str
    path: str
    blob: str = ""       # file name inside the checkpoint's `files/` dir, if any
    note: str = ""       # why there is no blob (too large, unreadable)

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "path": self.path, "blob": self.blob, "note": self.note}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Entry":
        return cls(
            kind=str(data.get("kind", MODIFIED)),
            path=str(data.get("path", "")),
            blob=str(data.get("blob", "")),
            note=str(data.get("note", "")),
        )


@dataclass
class Checkpoint:
    """One turn's worth of file changes."""

    dir: Path
    turn: int
    prompt: str
    started: float = field(default_factory=time.time)
    entries: list[Entry] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # paths too big to snapshot

    @property
    def files_dir(self) -> Path:
        return self.dir / "files"

    def paths(self) -> list[str]:
        seen: dict[str, None] = {}
        for entry in self.entries:
            seen.setdefault(entry.path, None)
        return list(seen)

    def has(self, path: Path) -> bool:
        return any(e.path == str(path) for e in self.entries)

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "turn": self.turn,
            "prompt": self.prompt,
            "started": self.started,
            "entries": [e.to_json() for e in self.entries],
            "skipped": self.skipped,
        }
        tmp = self.dir / (MANIFEST + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.dir / MANIFEST)

    @classmethod
    def load(cls, directory: Path) -> "Checkpoint | None":
        try:
            data = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return cls(
            dir=directory,
            turn=int(data.get("turn", 0)),
            prompt=str(data.get("prompt", "")),
            started=float(data.get("started", 0.0)),
            entries=[Entry.from_json(e) for e in data.get("entries", [])],
            skipped=[str(p) for p in data.get("skipped", [])],
        )

    def describe(self) -> str:
        when = time.strftime("%H:%M:%S", time.localtime(self.started))
        preview = self.prompt.strip().replace("\n", " ")
        if len(preview) > 60:
            preview = preview[:59] + "…"
        return f"turn {self.turn} · {when} · {len(self.paths())} file(s) · {preview}"


class CheckpointStore:
    """The checkpoints for one workspace, oldest first."""

    def __init__(
        self,
        root: Path,
        workspace: Path,
        keep: int = 10,
        max_bytes: int = 64 * 1024 * 1024,
        enabled: bool = True,
    ):
        self.root = Path(root)
        self.workspace = Path(workspace)
        self.keep = max(1, keep)
        self.max_bytes = max(0, max_bytes)
        self.enabled = enabled
        self.current: Checkpoint | None = None
        self._turn = 0

    # -- recording ---------------------------------------------------------
    def begin(self, prompt: str) -> None:
        """Open a checkpoint for a turn. Nothing is written until a file changes."""
        if not self.enabled:
            return
        self.finish()  # a previous turn that never got closed
        self._turn = self._next_turn()
        self.current = Checkpoint(
            dir=self.root / f"t{self._turn:04d}",
            turn=self._turn,
            prompt=prompt,
        )

    def finish(self) -> Checkpoint | None:
        """Close the open checkpoint. A turn that changed nothing leaves nothing."""
        cp, self.current = self.current, None
        if cp is None:
            return None
        if not cp.entries:
            _rmtree(cp.dir)
            return None
        cp.save()
        self._prune()
        return cp

    def _next_turn(self) -> int:
        existing = [cp.turn for cp in self.all()]
        return (max(existing) + 1) if existing else 1

    def snapshot(self, path: Path) -> None:
        """Record what ``path`` looks like now, before something changes it.

        Safe to call more than once for the same path in a turn: only the first call
        records, so a checkpoint always holds the pre-turn state.
        """
        cp = self.current
        if cp is None or not self.enabled or cp.has(path):
            return
        try:
            if path.is_dir():
                self._record_dir(cp, path)
            elif path.exists():
                self._record_file(cp, path)
            else:
                cp.entries.append(Entry(kind=CREATED, path=str(path)))
        except OSError as exc:
            # Never let bookkeeping break the tool the user asked for.
            cp.entries.append(
                Entry(kind=MODIFIED, path=str(path), note=f"could not snapshot: {exc}")
            )
            cp.skipped.append(str(path))

    def snapshot_new_dir(self, path: Path) -> None:
        """Record a directory we are about to create, so undo can remove it."""
        cp = self.current
        if cp is None or not self.enabled or cp.has(path) or path.exists():
            return
        cp.entries.append(Entry(kind=DIR_CREATED, path=str(path)))

    def _record_file(self, cp: Checkpoint, path: Path) -> None:
        size = path.stat().st_size
        if self.max_bytes and size > self.max_bytes:
            cp.entries.append(
                Entry(
                    kind=MODIFIED, path=str(path),
                    note=f"not snapshotted: {size / 1048576:.1f} MB exceeds the limit",
                )
            )
            cp.skipped.append(str(path))
            return
        cp.files_dir.mkdir(parents=True, exist_ok=True)
        blob = f"{len(cp.entries):04d}-{path.name}"
        shutil.copy2(path, cp.files_dir / blob)
        cp.entries.append(Entry(kind=MODIFIED, path=str(path), blob=blob))

    def _record_dir(self, cp: Checkpoint, path: Path) -> None:
        total = _tree_bytes(path, self.max_bytes)
        if self.max_bytes and total > self.max_bytes:
            cp.entries.append(
                Entry(
                    kind=DIR_DELETED, path=str(path),
                    note=f"not snapshotted: the tree exceeds {self.max_bytes // 1048576} MB",
                )
            )
            cp.skipped.append(str(path))
            return
        cp.files_dir.mkdir(parents=True, exist_ok=True)
        blob = f"{len(cp.entries):04d}-{path.name}-tree"
        shutil.copytree(path, cp.files_dir / blob, symlinks=True)
        cp.entries.append(Entry(kind=DIR_DELETED, path=str(path), blob=blob))

    def mark_deleted(self, path: Path) -> None:
        """Turn the snapshot for ``path`` into a deletion, so undo restores it."""
        cp = self.current
        if cp is None:
            return
        for entry in cp.entries:
            if entry.path == str(path) and entry.kind == MODIFIED:
                entry.kind = DELETED
                return

    # -- reading -----------------------------------------------------------
    def all(self) -> list[Checkpoint]:
        """Saved checkpoints, oldest first."""
        try:
            dirs = sorted(p for p in self.root.iterdir() if (p / MANIFEST).is_file())
        except OSError:
            return []
        found = [Checkpoint.load(d) for d in dirs]
        return [cp for cp in found if cp is not None]

    def latest(self) -> Checkpoint | None:
        saved = self.all()
        return saved[-1] if saved else None

    # -- restoring ---------------------------------------------------------
    def restore_to(self, turn: int | None = None) -> tuple[list[str], list[str]]:
        """Undo back to before ``turn`` (the newest checkpoint when None).

        Applies checkpoints newest-first: rewinding to before turn N has to undo
        every turn after N as well, or the tree ends up in a state that never
        existed. Returns (restored paths, problems).
        """
        saved = self.all()
        if not saved:
            return [], []
        target = saved[-1].turn if turn is None else turn
        chosen = [cp for cp in saved if cp.turn >= target]
        restored: list[str] = []
        problems: list[str] = []
        for cp in reversed(chosen):
            done, failed = _apply(cp)
            restored.extend(done)
            problems.extend(failed)
            _rmtree(cp.dir)
        return restored, problems

    def _prune(self) -> None:
        saved = self.all()
        for cp in saved[: max(0, len(saved) - self.keep)]:
            _rmtree(cp.dir)


def _apply(cp: Checkpoint) -> tuple[list[str], list[str]]:
    """Put one checkpoint's files back. Entries are undone in reverse order, so a
    move recorded as (source, destination) is unwound destination-first."""
    restored: list[str] = []
    problems: list[str] = []
    for entry in reversed(cp.entries):
        path = Path(entry.path)
        try:
            if entry.note and not entry.blob:
                problems.append(f"{path}: {entry.note}")
                continue
            if entry.kind == CREATED:
                if path.is_dir():
                    _rmtree(path)
                elif path.exists():
                    path.unlink()
                restored.append(str(path))
            elif entry.kind in (MODIFIED, DELETED):
                source = cp.files_dir / entry.blob
                if not source.is_file():
                    problems.append(f"{path}: the saved copy is missing")
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, path)
                restored.append(str(path))
            elif entry.kind == DIR_CREATED:
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
                    restored.append(str(path))
            elif entry.kind == DIR_DELETED:
                source = cp.files_dir / entry.blob
                if not source.is_dir():
                    problems.append(f"{path}: the saved copy of the directory is missing")
                    continue
                if path.exists():
                    _rmtree(path)
                shutil.copytree(source, path, symlinks=True)
                restored.append(str(path) + "/")
        except OSError as exc:
            problems.append(f"{path}: {exc}")
    return restored, problems


def _tree_bytes(path: Path, stop_at: int) -> int:
    """Total size of a tree, giving up early once it is clearly too big."""
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file() and not child.is_symlink():
                total += child.stat().st_size
        except OSError:
            continue
        if stop_at and total > stop_at:
            return total
    return total


def _rmtree(path: Path) -> None:
    try:
        shutil.rmtree(path)
    except (OSError, FileNotFoundError):
        pass
