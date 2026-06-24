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
    # Files the model has actually read (or had attached) this session. Used to
    # ground edits: a write/edit to a file not in here is refused so the model
    # can't blindly change a file it never looked at. Shared across the session.
    seen_files: set[str] = field(default_factory=set)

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

    def mark_seen(self, path: Path) -> None:
        self.seen_files.add(self.seen_key(path))

    def is_seen(self, path: Path) -> bool:
        return self.seen_key(path) in self.seen_files

    def truncate(self, text: str) -> str:
        limit = self.config.max_output_chars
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
