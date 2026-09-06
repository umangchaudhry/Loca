"""Tool primitives: the Tool dataclass, the execution context, and the registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING

from rich.console import Console

from ..config import Config

if TYPE_CHECKING:
    from ..permissions import PermissionManager
    from ..skills import SkillManager


@dataclass
class ToolContext:
    """Shared state handed to every tool at execution time."""

    config: Config
    console: Console
    permissions: "PermissionManager"
    workspace: Path
    skills: "SkillManager"
    # Back-reference to the owning session (an agent.Agent). Set after the
    # registry is built; used by the sub-agent and model-config tools.
    core: Any = None
    # Per-turn file checkpoints (a checkpoints.CheckpointStore), so /undo can put a
    # bad edit back. Set with the registry; None disables recording.
    checkpoints: Any = None
    # Files the model has actually read (or had attached) this session, mapped to
    # what was on disk at the time: (mtime_ns, size, whether the WHOLE file was
    # shown). Used to ground edits — a write/edit to a file not in here is refused
    # so the model can't change a file it never looked at, and a file that changed
    # since (the user edited it in their editor) has to be re-read rather than
    # overwritten from a stale picture. Shared across the session.
    seen_files: dict[str, tuple[int, int, bool]] = field(default_factory=dict)

    def resolve(self, path: str) -> Path:
        """Resolve a (possibly relative) path against the workspace."""
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = self.workspace / p
        return p

    def seen_key(self, path: Path) -> str:
        try:
            return str(path.resolve())
        except OSError:
            return str(path)

    @staticmethod
    def _stamp(path: Path) -> tuple[int, int]:
        try:
            st = path.stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return 0, 0

    def mark_seen(self, path: Path, full: bool = True) -> None:
        """Record that the model saw this file. ``full=False`` means it saw only part
        of it (a line range, or content clipped by an output limit)."""
        mtime, size = self._stamp(path)
        self.seen_files[self.seen_key(path)] = (mtime, size, full)

    def seen_full(self, path: Path) -> bool:
        """Whether the whole file (not just part of it) was shown to the model."""
        entry = self.seen_files.get(self.seen_key(path))
        return bool(entry and entry[2])

    def forget_seen(self, path: Path) -> None:
        self.seen_files.pop(self.seen_key(path), None)

    def is_seen(self, path: Path, require_full: bool = False) -> bool:
        entry = self.seen_files.get(self.seen_key(path))
        if entry is None:
            return False
        mtime, size, full = entry
        if require_full and not full:
            return False
        if (mtime, size) != self._stamp(path):
            return False  # changed on disk since it was read
        return True

    def seen_reason(self, path: Path, require_full: bool = False) -> str:
        """Why ``is_seen`` said no — so the tool can tell the model what to fix."""
        entry = self.seen_files.get(self.seen_key(path))
        if entry is None:
            return "never read"
        mtime, size, full = entry
        if (mtime, size) != self._stamp(path):
            return "changed on disk since you read it"
        if require_full and not full:
            return "only partly read"
        return "seen"

    def snapshot(self, path: Path) -> None:
        """Record what ``path`` holds now, before this tool changes it.

        Call it after the permission gate and immediately before the write: a denied
        action changes nothing and should leave no checkpoint entry."""
        store = self.checkpoints
        if store is not None:
            store.snapshot(path)

    def snapshot_new_dir(self, path: Path) -> None:
        store = self.checkpoints
        if store is not None:
            store.snapshot_new_dir(path)

    def mark_deleted(self, path: Path) -> None:
        """Say that the path just snapshotted is being removed, not rewritten."""
        store = self.checkpoints
        if store is not None:
            store.mark_deleted(path)

    def truncate(self, text: str, limit: int | None = None) -> str:
        limit = limit or self.config.max_output_chars
        if len(text) <= limit:
            return text
        head = text[: limit // 2]
        tail = text[-limit // 2 :]
        omitted = len(text) - limit
        return f"{head}\n\n... [truncated {omitted} chars] ...\n\n{tail}"


# A tool's run function: (args, ctx) -> result string.
RunFn = Callable[[dict[str, Any], ToolContext], str]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema for the arguments object
    run: RunFn

    def schema(self) -> dict[str, Any]:
        """OpenAI tools-array entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def add_many(self, tools: list[Tool]) -> None:
        for t in tools:
            self.add(t)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self, names: list[str] | set[str] | None = None) -> list[dict[str, Any]]:
        if names is None:
            return [t.schema() for t in self._tools.values()]
        return [self._tools[n].schema() for n in self._tools if n in set(names)]

    def execute(self, name: str, args: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'. Available: {', '.join(self.names())}"
        try:
            return tool.run(args, self.ctx)
        except Exception as exc:  # tools should be robust; surface errors to the model
            return f"Error while running '{name}': {type(exc).__name__}: {exc}"
