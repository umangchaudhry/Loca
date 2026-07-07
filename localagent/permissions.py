"""Permission handling for risky tools (shell commands, file writes).

Two layers:

1. **Permission modes** (``ask`` / ``allowlist`` / ``auto``) — the coarse default.
2. **Rules** — fine-grained ``allow`` / ``deny`` / ``ask`` patterns that override the
   mode, e.g. ``deny = ["run_shell(git push*)", "write_file(*.env)"]``. Rule form
   is ``Tool(glob)`` or ``Tool``; ``Tool`` may be a Loca tool name, an alias
   (``Bash``/``Shell``→run_shell, ``Write``→write_file, ``Edit``→edit_file,
   ``Read``→read_file), or ``*``. Precedence: deny > ask > allow.

Plus **workspace sandboxing**: file paths outside the workspace prompt for
confirmation unless an explicit allow rule permits them.
"""

from __future__ import annotations

import re
import shlex
import sys
import threading
from fnmatch import fnmatch
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.prompt import Prompt

from .config import Config

# Shell metacharacters that chain or redirect commands.
_CHAINING = re.compile(r"[;&|]|\$\(|`|>|<|\bsudo\b")

_READONLY_BINS = {
    "ls", "pwd", "cat", "head", "tail", "wc", "echo", "date", "whoami",
    "grep", "rg", "find", "tree", "stat", "file", "which", "type", "jq",
    "env", "uname", "du", "df", "ps", "diff", "cut", "sort", "uniq", "awk", "sed",
}
_READONLY_GIT = {
    "status", "log", "diff", "show", "branch", "ls-files", "blame",
    "describe", "rev-parse", "shortlog", "reflog", "remote", "tag",
}

_ALIASES = {
    "bash": "run_shell", "shell": "run_shell",
    "write": "write_file", "edit": "edit_file", "read": "read_file",
}


class PermissionRules:
    def __init__(self, allow: list[str], deny: list[str], ask: list[str]):
        self._allow = [r for r in (self._parse(x) for x in allow) if r]
        self._deny = [r for r in (self._parse(x) for x in deny) if r]
        self._ask = [r for r in (self._parse(x) for x in ask) if r]

    @staticmethod
    def _parse(rule: str) -> tuple[str, str | None] | None:
        m = re.match(r"^\s*([A-Za-z_*]+)\s*(?:\((.*)\))?\s*$", rule)
        if not m:
            return None
        tool = m.group(1)
        tool = _ALIASES.get(tool.lower(), tool)
        return tool, m.group(2)

    def evaluate(self, tool_name: str, target: str) -> str | None:
        for bucket, name in ((self._deny, "deny"), (self._ask, "ask"), (self._allow, "allow")):
            for tool, pat in bucket:
                if tool not in ("*", tool_name):
                    continue
                if pat is None or fnmatch(target or "", pat):
                    return name
        return None


class PermissionManager:
    def __init__(self, config: Config, console: Console, workspace: Path | None = None):
        self.config = config
        self.console = console
        self.workspace = (workspace or Path(config.workspace)).expanduser().resolve()
        self._session_allow: set[str] = set()
        self.plan_mode: bool = config.plan_mode
        self.io_lock: threading.RLock = threading.RLock()
        self.rules = PermissionRules(config.allow_rules, config.deny_rules, config.ask_rules)

    @property
    def mode(self) -> str:
        return self.config.permission_mode

    def set_mode(self, mode: str) -> None:
        from .config import VALID_MODES

        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}")
        self.config.permission_mode = mode

    # -- shell classification -------------------------------------------
    def _binary_of(self, command: str) -> str | None:
        try:
            tokens = shlex.split(command)
        except ValueError:
            return None
        return tokens[0] if tokens else None

    def is_read_only(self, command: str) -> bool:
        if _CHAINING.search(command):
            return False
        binary = self._binary_of(command)
        if binary is None:
            return False
        if binary in _READONLY_BINS:
            return True
        if binary == "git":
            try:
                tokens = shlex.split(command)
            except ValueError:
                return False
            return len(tokens) >= 2 and tokens[1] in _READONLY_GIT
        return False

    def _is_allowlisted(self, command: str) -> bool:
        if _CHAINING.search(command):
            return False
        binary = self._binary_of(command)
        if binary is None:
            return False
        return binary in set(self.config.allowlist) or binary in self._session_allow

    def _within_workspace(self, path: Path) -> bool:
        try:
            return path.expanduser().resolve().is_relative_to(self.workspace)
        except (ValueError, OSError):
            return False

    # -- gates (return (ok, reason_if_denied)) --------------------------
    def gate_shell(self, command: str) -> tuple[bool, str | None]:
        decision = self.rules.evaluate("run_shell", command)
        if decision == "deny":
            return False, "Blocked by a deny rule (run_shell)."
        if decision == "allow":
            return True, None
        if decision == "ask":
            return self._ask_shell(command)
        if self.mode == "auto":
            return True, None
        if self.mode == "allowlist" and self._is_allowlisted(command):
            return True, None
        return self._ask_shell(command)

    def gate_path(self, tool_name: str, path: Path, action: str) -> tuple[bool, str | None]:
        decision = self.rules.evaluate(tool_name, str(path))
        if decision == "deny":
            return False, f"Blocked by a deny rule ({tool_name})."
        if decision == "allow":
            return True, None
        outside = self.config.restrict_to_workspace and not self._within_workspace(path)
        if outside or decision == "ask" or self.mode == "ask":
            note = "  [bold red](outside workspace)[/bold red]" if outside else ""
            ok = self._prompt(f"Allow file change?\n  [bold]{escape(action)}[/bold]{note}")
            return ok, (None if ok else "Denied by user.")
        return True, None  # allowlist / auto, inside workspace, no ask rule

    def _ask_shell(self, command: str) -> tuple[bool, str | None]:
        ok = self._prompt(f"Run shell command?\n  [bold]{escape(command)}[/bold]", command)
        return ok, (None if ok else "Denied by user.")

    # -- prompt ----------------------------------------------------------
    def _prompt(self, message: str, command: str | None = None) -> bool:
        # No TTY (e.g. `loca -p "…"` piped): can't ask, so deny safely instead of
        # blocking on stdin. Use --mode allowlist/auto for non-interactive runs.
        if not sys.stdin.isatty():
            self.console.print(
                f"[yellow]{message}[/yellow]\n"
                "[red]Auto-denied: no interactive terminal. Re-run with "
                "--mode allowlist or --mode auto to permit actions non-interactively.[/red]"
            )
            return False
        from . import repl  # local import avoids a load-time cycle

        # suspend_interrupt() restores normal terminal input so this prompt can be
        # answered (the Esc-interrupt listener otherwise owns stdin during a turn).
        with repl.suspend_interrupt(), self.io_lock:
            self.console.print(f"\n[yellow]{message}[/yellow]")
            choices = ["y", "n"]
            if command is not None:
                choices.append("a")  # always-allow this binary for the session
                # \[ stops Rich from eating the mnemonic brackets as markup tags.
                hint = r"\[y]es / \[n]o / \[a]lways allow this command"
            else:
                hint = r"\[y]es / \[n]o"
            answer = Prompt.ask(f"  {hint}", choices=choices, default="n").lower()
            if answer == "a" and command is not None:
                binary = self._binary_of(command)
                if binary:
                    self._session_allow.add(binary)
                return True
            return answer == "y"
