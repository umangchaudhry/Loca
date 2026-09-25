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

# Shell metacharacters that chain or redirect commands. A NEWLINE counts: `sh -c`
# runs "ls\nrm -rf build" as two commands, and without \n here that whole string
# classified as the read-only `ls` — passing both plan mode and the allowlist.
_CHAINING = re.compile(r"[;&|<>\n\r]|\$\(|\$\{|`|\bsudo\b")

# An inline environment assignment prefix ("FOO=bar cmd") hides the real binary.
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

# `2>&1` merges stderr into stdout. It writes nothing, runs nothing, and models
# append it to almost every command they want to read the output of — but it counts
# as a redirect, so it disqualified the command from the allowlist, from the
# read-only classification, and from ever being remembered. Removing it before those
# checks is safe: it cannot name a file (`2>out` still can, and still counts).
_STDERR_MERGE = re.compile(r"(?<!\S)2>&1(?!\S)")


def _without_stderr_merge(command: str) -> str:
    return _STDERR_MERGE.sub("", command).strip()

# Binaries that only read — mapped to argument prefixes that make them WRITE.
# Deliberately absent (they can mutate or execute in ways no flag check can catch):
#   sed  — `sed -i` edits in place
#   awk  — `print > file`, `system()`
#   env  — `env rm -rf x` executes anything
# They still work; they just ask for permission like any other command.
_READONLY_BINS: dict[str, tuple[str, ...]] = {
    "ls": (), "pwd": (), "cat": (), "head": (), "tail": (), "wc": (), "echo": (),
    "date": (), "whoami": (), "grep": (), "rg": (), "stat": (), "file": (),
    "which": (), "type": (), "jq": (), "uname": (), "du": (), "df": (), "ps": (),
    "diff": (), "cut": (), "uniq": (),
    "find": ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fls", "-fprintf"),
    "sort": ("-o", "--output"),
    "tree": ("-o",),
}
# git subcommands that only report. `branch`, `tag`, `remote` and `reflog` are NOT
# here: `git branch -D main` deletes, `git tag -d` deletes, `git remote add` writes
# config, `git reflog expire --expire=now` destroys reflogs.
_READONLY_GIT = {
    "status", "log", "diff", "show", "ls-files", "blame", "describe",
    "rev-parse", "shortlog", "grep", "ls-remote", "cherry", "cat-file",
}

_ALIASES = {
    "bash": "run_shell", "shell": "run_shell",
    "write": "write_file", "edit": "edit_file", "read": "read_file",
}


class PermissionRules:
    def __init__(self, allow: list[str], deny: list[str], ask: list[str]):
        self.invalid: list[str] = []
        self._allow = self._parse_all(allow)
        self._deny = self._parse_all(deny)
        self._ask = self._parse_all(ask)

    def _parse_all(self, rules: list[str]) -> list[tuple[str, str | None]]:
        parsed = []
        for raw in rules:
            rule = self._parse(raw)
            if rule is None:
                # A rule that doesn't parse used to vanish silently, so a user could
                # believe they had denied something they hadn't.
                self.invalid.append(raw)
            else:
                parsed.append(rule)
        return parsed

    def add(self, bucket: str, rule: str) -> bool:
        """Add a rule at runtime (the "always allow" answer). True if it parsed."""
        parsed = self._parse(rule)
        if parsed is None:
            return False
        {"allow": self._allow, "deny": self._deny, "ask": self._ask}[bucket].append(parsed)
        return True

    @staticmethod
    def _parse(rule: str) -> tuple[str, str | None] | None:
        # Digits, hyphens and '*' are allowed in the tool part: MCP tool names look
        # like mcp__github2__create_pr, and were silently dropped by the old pattern.
        m = re.match(r"^\s*([A-Za-z0-9_*?\[\]-]+)\s*(?:\((.*)\))?\s*$", rule)
        if not m:
            return None
        tool = m.group(1)
        tool = _ALIASES.get(tool.lower(), tool)
        return tool, m.group(2)

    def evaluate(self, tool_name: str, target: str) -> str | None:
        for bucket, name in ((self._deny, "deny"), (self._ask, "ask"), (self._allow, "allow")):
            for tool, pat in bucket:
                # The tool part may itself be a glob, so a whole MCP server can be
                # covered with one rule: deny_rules = ["mcp__github__*"].
                if tool not in ("*", tool_name) and not fnmatch(tool_name, tool):
                    continue
                if pat is None or fnmatch(target or "", pat):
                    return name
        return None



# Whether anyone can answer a question right now. A piped CLI can't, so asks are
# auto-denied; a front end that collects answers some other way (the web UI asks
# in the browser, and its process has no terminal at all) sets this to True.
ANSWERS_WITHOUT_TTY = False


def can_ask_user() -> bool:
    if ANSWERS_WITHOUT_TTY:
        return True
    try:
        return bool(sys.stdin.isatty())
    except Exception:  # closed or replaced stdin
        return False


class PermissionManager:
    def __init__(self, config: Config, console: Console, workspace: Path | None = None):
        self.config = config
        self.console = console
        self.workspace = (workspace or Path(config.workspace)).expanduser().resolve()
        # Directories the user approved reading outside the workspace, so one
        # approval covers the files next to it instead of prompting per file.
        self._session_read_ok: set[str] = set()
        self.plan_mode: bool = config.plan_mode
        self.io_lock: threading.RLock = threading.RLock()
        # Config rules plus the ones the user persisted by answering "always" before.
        from .settings import load_permission_rules

        saved = load_permission_rules(self.workspace)
        self.rules = PermissionRules(
            list(config.allow_rules) + saved.get("allow", []),
            list(config.deny_rules) + saved.get("deny", []),
            list(config.ask_rules) + saved.get("ask", []),
        )

    @property
    def mode(self) -> str:
        return self.config.permission_mode

    def set_mode(self, mode: str) -> None:
        from .config import VALID_MODES

        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}")
        self.config.permission_mode = mode

    # -- shell classification -------------------------------------------
    def _tokens(self, command: str) -> list[str] | None:
        try:
            return shlex.split(command)
        except ValueError:
            return None

    def _binary_of(self, command: str) -> str | None:
        tokens = self._tokens(command)
        if not tokens:
            return None
        # "FOO=bar rm -rf x" — the first token is an assignment, not the program.
        if _ENV_ASSIGN.match(tokens[0]):
            return None
        return tokens[0]

    def is_read_only(self, command: str) -> bool:
        """True only for commands that cannot change anything.

        This gate decides two things: what plan mode allows, and (in ask mode) what
        runs without interrupting the user. Both make it a security boundary, so it
        errs toward False — an unclassifiable command just gets a prompt."""
        command = _without_stderr_merge(command)
        if _CHAINING.search(command):
            return False
        tokens = self._tokens(command)
        if not tokens or _ENV_ASSIGN.match(tokens[0]):
            return False
        binary = tokens[0]
        if binary in _READONLY_BINS:
            forbidden = _READONLY_BINS[binary]
            return not any(t.startswith(f) for t in tokens[1:] for f in forbidden)
        if binary == "git":
            # `git -c core.pager='!sh -c ...' log` can execute arbitrary code, so any
            # global option before the subcommand disqualifies the command.
            return len(tokens) >= 2 and not tokens[1].startswith("-") and tokens[1] in _READONLY_GIT
        return False

    def _is_allowlisted(self, command: str) -> bool:
        command = _without_stderr_merge(command)
        if _CHAINING.search(command):
            return False
        binary = self._binary_of(command)
        if binary is None:
            return False
        return binary in set(self.config.allowlist)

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
            return self._ask_shell(command)  # an explicit ask rule always prompts
        if self.mode == "auto":
            return True, None
        # Commands that cannot change anything run without interrupting the user: a
        # prompt for `ls` or `git status` trains people to approve without reading,
        # which is worse than not asking. Rules above still override this.
        if self.is_read_only(command):
            return True, None
        if self.mode == "allowlist" and self._is_allowlisted(command):
            return True, None
        return self._ask_shell(command)

    def gate_path(
        self, tool_name: str, path: Path, action: str, force_ask: bool = False
    ) -> tuple[bool, str | None]:
        """Gate a file-changing action. ``force_ask`` always prompts unless an
        explicit allow rule matches — used for deletion, which no permission mode
        should perform silently."""
        decision = self.rules.evaluate(tool_name, str(path))
        if decision == "deny":
            return False, f"Blocked by a deny rule ({tool_name})."
        if decision == "allow":
            return True, None
        outside = self.config.restrict_to_workspace and not self._within_workspace(path)
        if force_ask or outside or decision == "ask" or self.mode == "ask":
            note = "  [bold red](outside workspace)[/bold red]" if outside else ""
            return self._decide(
                f"Allow file change?\n  [bold]{escape(action)}[/bold]{note}",
                rule=_path_rule(tool_name, path),
            )
        return True, None  # allowlist / auto, inside workspace, no ask rule

    def gate_move(self, src: Path, dst: Path, action: str) -> tuple[bool, str | None]:
        """Gate a move by BOTH endpoints.

        Gating only the destination meant a file could be moved out of the workspace
        with no prompt (a move is a delete for the source), and moved onto a path the
        model had never read."""
        for path in (src, dst):
            if self.rules.evaluate("move_path", str(path)) == "deny":
                return False, "Blocked by a deny rule (move_path)."
        allowed = all(self.rules.evaluate("move_path", str(p)) == "allow" for p in (src, dst))
        if allowed:
            return True, None
        outside = self.config.restrict_to_workspace and not (
            self._within_workspace(src) and self._within_workspace(dst)
        )
        asks = any(self.rules.evaluate("move_path", str(p)) == "ask" for p in (src, dst))
        if outside or asks or self.mode == "ask":
            note = "  [bold red](outside workspace)[/bold red]" if outside else ""
            return self._decide(
                f"Allow file change?\n  [bold]{escape(action)}[/bold]{note}",
                rule=_path_rule("move_path", dst),
            )
        return True, None

    def gate_read(self, tool_name: str, path: Path) -> tuple[bool, str | None]:
        """Gate a read/search. Reads inside the workspace are free (prompting for them
        would make the agent unusable), but the documented deny/ask rules apply — they
        used to be ignored entirely for read_file, grep, glob and list_dir — and
        ``restrict_to_workspace`` now covers reads too, asking once per directory."""
        decision = self.rules.evaluate(tool_name, str(path))
        if decision == "deny":
            return False, (
                f"Blocked by a deny rule ({tool_name}): reading {path} is not permitted."
            )
        if decision == "allow":
            return True, None
        outside = self.config.restrict_to_workspace and not self._within_workspace(path)
        if decision != "ask" and not outside:
            return True, None
        try:
            key = str(path.expanduser().resolve().parent)
        except OSError:
            key = str(path)
        if key in self._session_read_ok:
            return True, None
        note = "  [bold red](outside workspace)[/bold red]" if outside else ""
        ok = self._prompt(f"Allow reading?\n  [bold]{escape(str(path))}[/bold]{note}")
        if ok:
            self._session_read_ok.add(key)  # approving one file frees its directory
            return True, None
        return False, "Denied by user."

    def gate_tool(
        self, tool_name: str, target: str, read_only: bool = False
    ) -> tuple[bool, str | None]:
        """Gate a tool that isn't a file or shell action — today, MCP tools.

        MCP tools ran with no permission check and no plan-mode check at all, even
        though they reach outside the machine (issue trackers, databases, deploys).
        ``read_only`` marks a tool the server itself declares side-effect-free."""
        decision = self.rules.evaluate(tool_name, target or "")
        if decision == "deny":
            return False, f"Blocked by a deny rule ({tool_name})."
        if decision == "allow":
            return True, None
        if read_only and decision != "ask":
            return True, None
        if decision == "ask" or self.mode in ("ask", "allowlist"):
            return self._decide(
                f"Run tool?\n  [bold]{escape(tool_name)}[/bold]\n  {escape(target[:300])}",
                rule=tool_name,
            )
        return True, None  # auto

    def _ask_shell(self, command: str) -> tuple[bool, str | None]:
        return self._decide(
            f"Run shell command?\n  [bold]{escape(command)}[/bold]",
            rule=_shell_rule(command),
        )

    # -- prompt ----------------------------------------------------------
    def _decide(self, message: str, rule: str | None = None) -> tuple[bool, str | None]:
        """Ask the user, and act on the answer: allow once, allow always (session /
        project / global), deny, or deny with an instruction for the model.

        Returning the user's own words on a denial matters more than it looks: tools
        pass the reason straight back to the model, so "no — use the makefile instead"
        redirects it, where a bare "Denied by user." just invites the same attempt."""
        if not can_ask_user():
            self.console.print(
                f"[yellow]{message}[/yellow]\n"
                "[red]Auto-denied: no interactive terminal. Re-run with "
                "--mode allowlist or --mode auto to permit actions non-interactively.[/red]"
            )
            return False, "Denied: no interactive terminal to approve this."
        from . import repl  # local import avoids a load-time cycle

        options = ["Yes — allow once", "No"]
        if rule:
            # The rule can be long (an absolute path); an option line wider than the
            # terminal wraps into the next option and makes the menu unreadable.
            room = max(20, self.console.width - 26)
            shown = rule if len(rule) <= room else rule[: room - 1] + "…"
            options.insert(1, f"Yes, and always allow  {shown}")
        options.append("No — and tell Loca what to do instead")

        # suspend_interrupt() restores normal terminal input so this prompt can be
        # answered (the Esc-interrupt listener otherwise owns stdin during a turn).
        with repl.suspend_interrupt(), self.io_lock:
            self.console.print(f"\n[yellow]{message}[/yellow]")
            choice = repl.select(self.console, "  Allow?", options)
            if choice is None:
                return False, "Denied by user."
            answer = options[choice]
            if answer.startswith("Yes, and always"):
                self._remember(rule)  # the untruncated rule, not the shown label
                return True, None
            if answer.startswith("Yes"):
                return True, None
            if answer.startswith("No —"):
                feedback = Prompt.ask("  What should it do instead?").strip()
                if feedback:
                    return False, f"Denied by the user, who said: {feedback}"
            return False, "Denied by user."

    def _remember(self, rule: str) -> None:
        """Persist an "always allow" at the scope the user picks."""
        from . import repl
        from .settings import append_rule

        scopes = [
            "This session only",
            "This project (.loca/settings.toml)",
            "Everywhere (~/.loca/settings.toml)",
        ]
        choice = repl.select(self.console, "  Remember for…", scopes)
        self.rules.add("allow", rule)  # effective immediately either way
        if choice in (1, 2):
            scope = "project" if choice == 1 else "global"
            try:
                path = append_rule("allow", rule, scope=scope, workspace=self.workspace)
                self.console.print(f"[dim](saved to {path})[/dim]")
            except Exception as exc:
                self.console.print(f"[yellow](could not save the rule: {escape(str(exc))})[/yellow]")

    def _prompt(self, message: str, command: str | None = None) -> bool:
        """Boolean form of :meth:`_decide`, for callers that only need yes/no."""
        ok, _ = self._decide(message, rule=_shell_rule(command) if command else None)
        return ok


def _shell_rule(command: str | None) -> str | None:
    """The rule an "always allow this command" answer should write, or None when no
    rule can be offered safely.

    Two ways to get this wrong, both of which shipped:

    * Too broad by subcommand — approving `git status` must not also approve
      `git push`. So the rule keeps the subcommand where there is one.
    * Too broad by chaining — the model habitually writes
      `cd /project && python -m pytest`, whose first token is `cd`. The rule built
      from that was `run_shell(cd /project*)`, which then matched
      `cd /project && rm -rf .` and `cd /project && git push --force` as well.
      A command that chains, redirects, or substitutes therefore gets NO "always"
      option: only its own prompt, every time. (`cd <dir> && <cmd>` is unwrapped
      before it reaches here — see tools/shell.normalize_cd — so the common case
      still offers a rule, built from the real command.)
    """
    if not command or not command.strip():
        return None
    command = _without_stderr_merge(command)
    if _CHAINING.search(command):
        return None
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    if not tokens or _ENV_ASSIGN.match(tokens[0]):
        return None
    binary = tokens[0]
    # `-m <module>` names what actually runs, so keep it: the agent's most common
    # command deserves a rule for `python -m pytest`, not for all of `python`.
    if len(tokens) >= 3 and tokens[1] in ("-m", "--module"):
        return f"run_shell({binary} {tokens[1]} {tokens[2]}*)"
    if len(tokens) >= 2 and not tokens[1].startswith("-"):
        return f"run_shell({binary} {tokens[1]}*)"
    return f"run_shell({binary}*)"


def _path_rule(tool_name: str, path: Path) -> str:
    """Approving one file approves its directory, not the whole filesystem."""
    try:
        parent = path.expanduser().resolve().parent
    except OSError:
        parent = path.parent
    return f"{tool_name}({parent}/*)"
