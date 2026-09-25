"""Command-line entry point and interactive REPL for Loca."""

from __future__ import annotations

import argparse
import signal
import sys
import time
from collections import deque
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from . import __version__, display, download, repl, session as sessions
from .agent import Agent
from .config import VALID_EFFORT, VALID_MODES, VALID_ROUTING, load_config
from .display import safe
from .localmodels import discover, resolve_models_dir
from .mentions import build_turn_content

console = Console()

BANNER = """[bold]Loca[/bold] [dim]v{ver}[/dim] — local AI coding agent
{model_line}
Workspace: [dim]{ws}[/dim]
Type a request, or [bold]/[/bold] for commands. [dim]Shift+Tab cycles mode · Ctrl-S sends mid-turn · Esc interrupts · Ctrl-C quits.[/dim]"""

HELP = """\
[bold]Commands[/bold]
  /help            Show this help
  /init            Download + configure models for this machine (by RAM)
  /mode \\[m]        Set permission mode: ask | allowlist | auto (no arg = picker)
  /plan \\[on|off]   Toggle read-only plan mode
  /effort \\[level]  Set effort: low | medium | high | max (no arg = picker)
  /route \\[m]       Set routing mode: manual | auto (no arg = picker)
  /tier \\[name]     Set the default model tier (no arg = picker)
  /models          List model tiers and what the server currently has loaded
  /model \\[name]    Set the model id of the current default tier
  /skills          List installed skills (run one with /<skill-name> \\[args])
  /tools           List enabled tools
  /memory \\[edit]   Show loaded memory files (/memory edit \\[global] opens $EDITOR)
  /commands        List user-defined slash commands (.loca/commands/*.md)
  /doctor          Diagnose model servers: memory, state, restarts, logs
  /mcp             List connected MCP servers and their tools
  /agents          List named sub-agents (.loca/agents/*.md)
  /hooks           List configured lifecycle hooks (and rejected entries)
  /todos           Show the current task checklist
  /undo \\[turn]     Revert the file changes of the last turn (/undo list to see them)
  /compact         Summarize older turns to free up context now
  /context, /cost  Show context-window usage and token estimates
  /save \\[name]     Save the conversation
  /resume \\[name]   Resume a saved conversation (no name = list)
  /sessions        List saved conversations
  /clear           Clear the conversation (reloads skills + memory)
  /exit, /quit     Quit

[bold]Permission modes[/bold]
  ask        Approve every shell command / file write
  allowlist  Auto-run allowlisted commands; ask for the rest
  auto       Run everything without asking (sandboxes only)

[bold]Routing modes[/bold]
  manual     Always use the default tier
  auto       Classify each task and pick a tier (needs 2+ tiers)

[bold]Skills vs. commands[/bold]
  Skills      Task instructions in <name>/SKILL.md, discovered from .loca/skills
              (and .claude/skills). Run with /<skill-name> \\[args], or just describe
              the task and Loca loads the matching skill on its own.
  Commands    Prompt templates in .loca/commands/*.md. Run with /<command> \\[args].

[bold]Keys[/bold]
  Shift+Tab        Cycle mode: ask → auto → plan
  Esc              Interrupt the running turn (twice to force)
  Ctrl-C           Cancel the turn; again to quit
  Ctrl-O           Show/hide the model's thinking
  Alt+Enter        New line without sending
  @path            Attach a file (or an image) to your message

You can also just ask in plain English, e.g. "use the small model" or
"auto-pick models" — the agent will reconfigure itself.
"""


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="loca", description="Local AI coding agent.")
    p.add_argument("--version", action="version", version=f"loca {__version__}")
    p.add_argument("--init", action="store_true", help="Set up models for this machine (RAM-aware) + write config, then exit.")
    p.add_argument("--model", help="Model id to use (overrides config).")
    p.add_argument("--base-url", dest="base_url", help="OpenAI-compatible base URL.")
    p.add_argument("--mode", choices=VALID_MODES, help="Permission mode.")
    p.add_argument("--route", choices=VALID_ROUTING, dest="routing_mode", help="Routing mode.")
    p.add_argument("--effort", choices=VALID_EFFORT, help="Effort level.")
    p.add_argument("--tier", dest="default_tier", help="Default model tier.")
    p.add_argument("--plan", action="store_true", help="Start in read-only plan mode.")
    p.add_argument("--no-stream", action="store_true", help="Disable streaming output.")
    p.add_argument("--workspace", help="Directory the agent operates in.")
    p.add_argument("--resume", metavar="NAME", help="Resume a saved session by name.")
    p.add_argument(
        "--continue", dest="cont", action="store_true",
        help="Resume this project's most recent conversation (autosaved every turn).",
    )
    p.add_argument("-p", "--prompt", help="Run a single prompt non-interactively and exit.")
    p.add_argument("--models-dir", dest="models_dir", help="Folder of local .gguf models.")
    p.add_argument(
        "--models", action="store_true", dest="list_models",
        help="List configured tiers and local GGUF models, then exit.",
    )
    p.add_argument(
        "--pull", metavar="MODEL", nargs="?", const="",
        help="Download a curated model into the models folder (no value lists options), then exit.",
    )
    p.add_argument(
        "--setup-llama", action="store_true", dest="setup_llama",
        help="Download a prebuilt llama-server into ~/.loca/bin (no Homebrew), then exit.",
    )
    return p


def _banner_model_line(agent: Agent, preloaded: tuple[str, ...] | list[str] = ()) -> tuple[str, bool]:
    """The banner's model line and whether setup is still needed.

    Lists EVERY configured tier (default first), not just the default one — a
    two-tier setup runs two models (e.g. a large main agent plus a small tier
    for routing, low-effort turns, and compaction summaries), and the banner
    should say so. Only the default tier is resolved against a server (fail
    fast without blocking startup on secondary endpoints); other tiers show
    their configured gguf/model names. ``preloaded`` names the tiers whose
    llama-servers were already started at startup (loading in the background),
    so the note can say what's loading now vs. on first use.
    """
    default_tier = agent.models.default_tier()
    default_spec = agent.models.spec(default_tier)
    if default_spec.gguf:
        gguf_path = Path(default_spec.gguf).expanduser()
        default_name = gguf_path.name if gguf_path.is_file() else None
    else:
        try:
            default_name = agent.models.client().resolve_model()
        except Exception:
            default_name = None
    if default_name is None:
        return "Model: [cyan](none yet)[/cyan]", True

    tiers = [default_tier] + [t for t in agent.models.tiers() if t != default_tier]
    # A server adopted from a previous session is already loaded; saying "loading
    # now" about it is the first line a returning user reads, and it was wrong.
    try:
        ready = set(agent.llama.resident_tiers())
    except Exception:
        ready = set()
    if len(tiers) == 1:
        note = ""
        if default_spec.gguf:
            status = (
                "ready" if default_tier in ready
                else "loading now" if default_tier in preloaded
                else "loads on first message"
            )
            note = f" [dim](llama.cpp · {status})[/dim]"
        return f"Model: [cyan]{default_name}[/cyan]{note}", False

    pieces = []
    for tier in tiers:
        spec = agent.models.spec(tier)
        if tier == default_tier:
            name = default_name
        else:
            name = Path(spec.gguf).name if spec.gguf else (spec.model or "(auto)")
        tag = f"{tier} · default" if tier == default_tier else tier
        pieces.append(f"[cyan]{name}[/cyan] [dim]({tag})[/dim]")
    note = ""
    gguf_tiers = [t for t in tiers if agent.models.spec(t).gguf]
    if gguf_tiers:
        loaded = [t for t in gguf_tiers if t in ready]
        pre = [t for t in gguf_tiers if t in preloaded and t not in ready]
        lazy = [t for t in gguf_tiers if t not in preloaded and t not in ready]
        bits = []
        if loaded:
            bits.append(f"{', '.join(loaded)} ready")
        if pre:
            bits.append(f"{', '.join(pre)} loading now")
        if lazy:
            bits.append(f"{', '.join(lazy)} loads on first use")
        note = " [dim]— llama.cpp · " + " · ".join(bits) + "[/dim]"
    return "Models: " + " + ".join(pieces) + note, False


def _local_models_text(config) -> str:
    """A listing of discovered local GGUFs, marking which tier (if any) uses each."""
    d = resolve_models_dir(config.models_dir)
    found = discover(config.models_dir)
    used: dict[str, list[str]] = {}
    for tier, spec in (config.models or {}).items():
        if getattr(spec, "gguf", ""):
            used.setdefault(str(Path(spec.gguf).expanduser().resolve()), []).append(tier)
    lines = [f"[bold]Local models[/bold] [dim]({d})[/dim]"]
    if not found:
        lines.append("  [dim](none yet — drop a .gguf here, or run `loca --pull <name>`)[/dim]")
    else:
        for lm in found:
            tiers = used.get(str(lm.path.expanduser().resolve()), [])
            tag = f" [green]→ {', '.join(tiers)}[/green]" if tiers else ""
            shard = f" [dim]·{lm.files} shards[/dim]" if lm.files > 1 else ""
            lines.append(f"  - {lm.name} [dim]({lm.size_gb:.1f} GB){shard}[/dim]{tag}")
    return "\n".join(lines)


# One-line hints shown in the arrow-key pickers (bare /effort, /mode, /route).
_EFFORT_HINTS = {
    "low": "fast & minimal — cheap tier, fewest steps",
    "medium": "balanced — verify the important parts",
    "high": "thorough — power tier, more steps, verify work",
    "max": "most rigorous — deep verification, sub-agents",
}
_MODE_HINTS = {
    "ask": "approve every shell command / file write",
    "allowlist": "auto-run allowlisted commands; ask for the rest",
    "auto": "run everything without asking",
}
_ROUTE_HINTS = {
    "manual": "always use the default tier",
    "auto": "classify each task and pick a tier",
}


def _pick(title: str, options: list[str], hints: dict[str, str], current: str) -> str | None:
    """Arrow-key selection among options with the current value preselected.
    Returns the chosen option, or None if cancelled (Esc)."""
    labels = [
        f"{o} — {hints.get(o, '')}".rstrip(" —") + (" (current)" if o == current else "")
        for o in options
    ]
    default = options.index(current) if current in options else 0
    idx = repl.select(console, title, labels, default=default)
    return options[idx] if idx is not None else None


class PendingTurn:
    """A slash command that needs a model turn.

    `_slash` returns one instead of running the turn itself: a skill or custom
    command is a turn like any other, and running it inline inside the command
    handler skipped everything `_interactive` wraps a typed message in — the live
    input area, Esc-to-interrupt, the status line, the completion bell, and the
    per-turn autosave. A Ctrl-C during one had no handler at all and tore the
    session down with a traceback.
    """

    def __init__(self, run):
        self.run = run


def _memory_command(agent: Agent, arg: str) -> None:
    """Show every memory layer the system prompt was built from, or edit one.

    Showing only the project file hid the global one (and any ancestor's), which
    the model was following all the same."""
    from . import memory

    project = Path(agent.config.memory_file)
    if not project.is_absolute():
        project = agent.workspace / project
    words = arg.split()
    if words and words[0] == "edit":
        which = words[1] if len(words) > 1 else "project"
        if which not in ("project", "global"):
            console.print("[yellow]Usage: /memory edit \\[project|global][/yellow]")
            return
        target = memory.USER_MEMORY if which == "global" else project
        _edit_file(target)
        agent.refresh_system()  # memory is read when the system prompt is built
        console.print(f"[dim](reloaded instructions from {safe(target)})[/dim]")
        return
    blocks = memory.load_memory_blocks(agent.workspace, agent.config.memory_file)
    paths = [path for path, _ in blocks]
    if not paths:
        console.print(
            f"[dim]No memory files. /memory edit creates {safe(project)}; "
            "/memory edit global creates one for every project.[/dim]"
        )
        return
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        console.print(Panel(Text(text), title=str(path)))


def _edit_file(path: Path) -> None:
    import os
    import shlex
    import subprocess

    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([*shlex.split(editor), str(path)], check=False)
    except (OSError, ValueError) as exc:
        console.print(display.err_line(exc))


def _slash(agent: Agent, line: str) -> bool | PendingTurn:
    """Handle a /command.

    Returns False to signal exit, a :class:`PendingTurn` for a command that needs a
    model turn (the caller runs it through the live-turn path), else True.
    """
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/help":
        console.print(HELP)
    elif cmd == "/mode":
        if not arg:
            arg = _pick("Permission mode:", list(VALID_MODES), _MODE_HINTS, agent.permissions.mode)
        if arg:
            try:
                agent.permissions.set_mode(arg)
                console.print(f"Permission mode set to [yellow]{safe(arg)}[/yellow].")
            except ValueError as exc:
                console.print(f"[red]{safe(exc)}[/red]")
        else:
            console.print(f"Permission mode: [yellow]{agent.permissions.mode}[/yellow]")
    elif cmd == "/plan":
        if arg in ("off", "false", "0"):
            agent.set_plan_mode(False)
        elif arg in ("on", "true", "1", ""):
            agent.set_plan_mode(not agent.plan_mode if arg == "" else True)
        console.print(f"Plan mode: [yellow]{'ON' if agent.plan_mode else 'OFF'}[/yellow]")
    elif cmd == "/effort":
        if not arg:
            arg = _pick("Effort level:", list(VALID_EFFORT), _EFFORT_HINTS, agent.config.effort)
        if arg:
            try:
                agent.set_effort(arg)
                console.print(f"Effort set to [yellow]{safe(arg)}[/yellow].")
            except ValueError as exc:
                console.print(f"[red]{safe(exc)}[/red]")
        else:
            console.print(f"Effort: [yellow]{agent.config.effort}[/yellow]")
    elif cmd == "/route":
        if not arg:
            arg = _pick("Routing mode:", list(VALID_ROUTING), _ROUTE_HINTS, agent.config.routing_mode) or ""
        if arg:
            if arg not in VALID_ROUTING:
                console.print(f"[red]routing mode must be one of {VALID_ROUTING}[/red]")
            elif arg == "auto" and len(agent.models.tiers()) < 2:
                console.print("[red]auto routing needs 2+ model tiers (see /models)[/red]")
            else:
                agent.config.routing_mode = arg
                console.print(f"Routing mode set to [yellow]{safe(arg)}[/yellow].")
        else:
            console.print(f"Routing mode: [yellow]{agent.config.routing_mode}[/yellow]")
    elif cmd == "/tier":
        if not arg and len(agent.models.tiers()) > 1:
            hints = {t: agent.models.spec(t).description for t in agent.models.tiers()}
            arg = _pick("Default tier:", agent.models.tiers(), hints, agent.models.default_tier()) or ""
        if arg:
            if not agent.models.has_tier(arg):
                console.print(f"[red]Unknown tier. Tiers: {', '.join(agent.models.tiers())}[/red]")
            else:
                agent.config.default_tier = arg
                agent.main.tier = arg
                console.print(f"Default tier set to [cyan]{safe(arg)}[/cyan].")
        else:
            console.print(f"Default tier: [cyan]{agent.models.default_tier()}[/cyan]")
    elif cmd == "/models":
        console.print(_local_models_text(agent.config))
        console.print("[bold]Configured tiers[/bold]\n" + agent.models.describe())
        if agent.config.vision_tier:
            console.print(f"[dim]vision tier: {agent.config.vision_tier}[/dim]")
        console.print("[bold]Managed llama-servers[/bold]\n" + agent.llama.describe())
        loaded = agent.models.list_server_models()
        console.print("\n[bold]Loaded on server[/bold]\n" + ("\n".join(f"  - {m}" for m in loaded) or "  (none / server unreachable)"))
    elif cmd == "/model":
        tier = agent.models.default_tier()
        if arg:
            matches = [lm for lm in discover(agent.config.models_dir) if lm.matches(arg)]
            if matches:
                lm = min(matches, key=lambda m: len(m.name))  # closest/shortest match
                agent.use_local_model(lm, tier)
                console.print(
                    f"Tier [cyan]{tier}[/cyan] → local model [green]{lm.name}[/green] "
                    f"({lm.size_gb:.1f} GB). Loading now, in the background."
                )
            else:
                agent.models.spec(tier).model = arg
                agent.models._clients.pop(tier, None)  # rebuild client with the new id
                console.print(f"Set tier [cyan]{tier}[/cyan] model id to [cyan]{safe(arg)}[/cyan].")
        else:
            spec = agent.models.spec(tier)
            cur = Path(spec.gguf).name if spec.gguf else (spec.model or "(auto)")
            console.print(f"Tier [cyan]{tier}[/cyan] model: [cyan]{safe(cur)}[/cyan]")
    elif cmd == "/skills":
        console.print(agent.skills.catalog())
    elif cmd == "/tools":
        console.print("\n".join(f"  - {n}" for n in agent.registry.names()))
    elif cmd == "/memory":
        _memory_command(agent, arg)
    elif cmd == "/undo":
        if arg in ("list", "ls", "show"):
            console.print(agent.checkpoint_report())
        else:
            turn = None
            if arg:
                try:
                    turn = int(arg.lstrip("t#"))
                except ValueError:
                    console.print(
                        f"[red]/undo takes a turn number or 'list', not {safe(arg)}.[/red]"
                    )
                    return True
            # markup=False, so the message must not be escaped as well: doing both
            # printed a literal "\[dim]" in the transcript.
            console.print(agent.undo(turn), markup=False, highlight=False)
    elif cmd == "/todos":
        if not agent.todos:
            console.print("[dim]No todos.[/dim]")
        else:
            marks = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
            console.print("\n".join(f"{marks.get(t['status'], '[ ]')} {safe(t['content'])}" for t in agent.todos))
    elif cmd == "/save":
        try:
            name = sessions.save(agent, arg or None)
            console.print(f"Saved session as [green]{safe(name)}[/green].")
        except Exception as exc:
            console.print(f"[red]Save failed: {safe(exc)}[/red]")
    elif cmd == "/resume":
        if arg:
            try:
                console.print(safe(sessions.resume(agent, arg)))
            except Exception as exc:
                console.print(f"[red]Resume failed: {safe(exc)}[/red]")
        else:
            found = sessions.entries(agent.workspace)
            if not found:
                console.print("[dim]No saved conversations yet.[/dim]")
            else:
                labels = [
                    f"{e['saved_at'] or '?'} · {e['messages']} msgs · {e['preview']}"
                    for e in found[:20]
                ]
                choice = repl.select(console, "Resume which conversation?", labels)
                if choice is not None:
                    try:
                        console.print(safe(sessions.resume_path(agent, found[choice]["path"])))
                    except Exception as exc:
                        console.print(f"[red]Resume failed: {safe(exc)}[/red]")
    elif cmd == "/sessions":
        names = sessions.list_sessions()
        console.print("Saved sessions:\n" + ("\n".join(f"  - {n}" for n in names) or "  (none)"))
    elif cmd == "/compact":
        console.print(agent.compact())
    elif cmd in ("/context", "/cost"):
        console.print(agent.context_report())
    elif cmd == "/commands":
        console.print(agent.commands.catalog())
    elif cmd == "/doctor":
        console.print(agent.llama.diagnostics())
    elif cmd == "/mcp":
        console.print("[bold]MCP servers[/bold]\n" + agent.mcp.describe())
    elif cmd == "/agents":
        console.print("[bold]Named sub-agents[/bold]\n" + agent.agentdefs.catalog())
    elif cmd == "/hooks":
        # Hook commands are untrusted config text — escape before printing.
        console.print("[bold]Lifecycle hooks[/bold]\n" + safe(agent.hooks.describe()))
    elif cmd == "/init":
        from . import setup

        if setup.run_init(console, agent.config.models_dir):
            agent.reload_models()
            note = " (loading in the background)" if agent.preload_local_models() else ""
            console.print(f"[dim]Default tier: {agent.models.default_tier()}{note}.[/dim]")
    elif cmd == "/clear":
        agent.clear()
        console.print("[dim]Conversation cleared.[/dim]")
    else:
        # Fall through to user-defined commands, then skills, then MCP prompts.
        # Commands win over skills on a name clash (a command is an explicit template;
        # a skill is a richer instruction set also reachable by intelligent invocation).
        name = cmd[1:]
        custom = agent.commands.get(name)
        if custom is not None:
            prompt = custom.render(arg)
            return PendingTurn(lambda: agent.run_turn(prompt))
        elif agent.skills.get(name) is not None:
            return PendingTurn(lambda: agent.run_skill(name, arg))
        elif name in agent.mcp.prompt_names():
            rendered = agent.mcp.render_prompt(name, _mcp_prompt_args(agent.mcp, name, arg))
            if rendered:
                return PendingTurn(lambda: agent.run_turn(rendered))
            console.print(f"[red]MCP prompt '{safe(name)}' returned nothing.[/red]")
        else:
            console.print(f"[red]Unknown command: {safe(cmd)}[/red] (try /help)")
    return True


def _install_signal_handlers() -> None:
    """Unwind on SIGHUP/SIGTERM so the cleanup in :func:`main` actually runs.

    Python's default handling for a hangup kills the process outright, skipping
    ``finally`` blocks and ``atexit``: closing the terminal on a session left a
    20+GB llama-server resident (the next launch reaps it, but the memory is gone
    until then). Raising SystemExit instead lets the normal exit path stop the
    servers, the MCP clients and the background processes.
    """

    def _bail(signum, _frame):
        raise SystemExit(128 + signum)

    for name in ("SIGHUP", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue  # not on this platform (Windows has no SIGHUP)
        try:
            signal.signal(sig, _bail)
        except (ValueError, OSError):
            pass  # not the main thread: leave the default behaviour alone


def _mcp_prompt_args(manager, name: str, arg: str) -> dict:
    decl = manager.prompt_arguments(name)
    if decl and len(decl) == 1 and "=" not in arg:
        return {decl[0]: arg} if arg else {}
    out = {}
    for tok in arg.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def _interactive(agent: Agent) -> None:
    session = repl.build_session(agent, console)
    pending: deque[str] = deque()  # messages queued while a turn was running
    draft = ""  # input typed but not submitted during a turn

    def read() -> str:
        nonlocal draft
        if session is not None:
            text = repl.prompt_area(session, console, default=draft)
            draft = ""
            return text
        return input("\n› ")

    while True:
        if pending:
            line = pending.popleft()
            console.print(f"› {line}", style="bold", markup=False, highlight=False)
        else:
            try:
                line = read()
            except KeyboardInterrupt:  # Ctrl-C quits
                console.print("\n[dim]Bye.[/dim]")
                return
            except EOFError:  # Ctrl-D no longer quits
                console.print("[dim](Ctrl-C or /exit to quit)[/dim]")
                continue
        if not line.strip():
            continue

        run: "callable | None" = None
        if line.strip().startswith("/"):
            outcome = _slash(agent, line)
            if outcome is False:
                console.print("[dim]Bye.[/dim]")
                return
            if not isinstance(outcome, PendingTurn):
                continue
            run = outcome.run  # a skill / custom command / MCP prompt: a turn
        else:
            # A collapsed paste is a placeholder in the input line; the model gets the
            # real text.
            line = repl.expand_pastes(session, line)
            content, attached = build_turn_content(line, agent.workspace)
            if attached:
                names = ", ".join(a.describe() for a in attached)
                console.print(f"[dim](attached: {safe(names)})[/dim]")
                agent.note_seen_paths(attached)  # attached files count as read
            run = lambda: agent.run_turn(content)  # noqa: E731 - one-line thunk

        turn_started = time.monotonic()
        try:
            # Run the turn with the input area kept live: typing queues the next
            # message, Shift+Tab changes mode, Esc interrupts, Ctrl-C quits.
            turn = repl.run_turn_live(
                session, run, console,
                on_cancel=agent.request_cancel,  # stops sub-agents, not just the turn
                on_steer=agent.steer,  # ctrl-s: hand a message to the running turn
            )
            if turn is not None:
                pending.extend(turn.queued)
                draft = turn.draft
            console.print(f"[dim]· {agent.status_line()}[/dim]")
            # A local turn can take minutes; ring once so the user can look away.
            if getattr(agent.config, "bell", True) and time.monotonic() - turn_started > 3:
                console.bell()
        except (repl.ReplExit, KeyboardInterrupt):  # Ctrl-C during a turn quits
            console.print("\n[dim]Bye.[/dim]")
            return
        except Exception as exc:
            console.print(display.err_line(exc))
        finally:
            # Snapshot after every turn — including an interrupted or failed one, which
            # is exactly when the user most wants the conversation back.
            sessions.autosave(agent)


def main(argv: list[str] | None = None) -> int:
    global console

    args = _build_parser().parse_args(argv)
    _install_signal_handlers()
    if args.prompt:
        # One-shot mode is used from scripts: stdout must carry the ANSWER and
        # nothing else, so the whole trace (reasoning, tool lines, warnings) goes to
        # stderr. `loca -p "..." > answer.txt` used to capture the tool trace,
        # interleaved with the answer, wrapped at 80 columns.
        console = Console(stderr=True)

    if args.init:
        from . import setup

        cfg = load_config({"models_dir": args.models_dir} if args.models_dir else None)
        return 0 if setup.run_init(console, cfg.models_dir) else 1

    if args.setup_llama:
        from . import provision

        try:
            provision.setup_llama(console)
        except Exception as exc:
            console.print(f"[red]Setup failed: {safe(exc)}[/red]")
            return 1
        return 0

    # --pull / --models operate on the models folder and exit (no session needed).
    if args.pull is not None:
        config = load_config({"models_dir": args.models_dir} if args.models_dir else None)
        if not args.pull:
            console.print(download.available())
            return 0
        try:
            download.pull(args.pull, config.models_dir)
        except Exception as exc:
            console.print(f"[red]Pull failed: {safe(exc)}[/red]")
            return 1
        console.print(f"[green]Downloaded[/green] {args.pull} → {resolve_models_dir(config.models_dir)}")
        return 0

    if args.list_models:
        from .llm import ModelRegistry

        config = load_config({"models_dir": args.models_dir} if args.models_dir else None)
        console.print(_local_models_text(config))
        console.print("\n[bold]Configured tiers[/bold]\n" + ModelRegistry(config).describe())
        return 0

    overrides = {
        "model": args.model,
        "base_url": args.base_url,
        "permission_mode": args.mode,
        "routing_mode": args.routing_mode,
        "effort": args.effort,
        "default_tier": args.default_tier,
        "workspace": args.workspace,
        "models_dir": args.models_dir,
    }
    config = load_config({k: v for k, v in overrides.items() if v})
    if args.plan:
        config.plan_mode = True
    if args.no_stream:
        config.stream = False

    try:
        agent = Agent(config, console=console)
    except Exception as exc:
        console.print(f"[red]Failed to start: {safe(exc)}[/red]")
        return 1

    if args.resume:
        try:
            console.print(safe(sessions.resume(agent, args.resume)))
        except Exception as exc:
            console.print(f"[red]Resume failed: {safe(exc)}[/red]")
            return 1
    elif args.cont:
        message = sessions.load_latest(agent)
        console.print(
            safe(message) if message
            else "[dim]No previous conversation for this folder yet.[/dim]"
        )

    # Resolve the default tier's model now so we fail fast with a friendly message.
    setup_hint = (
        "No models yet — run [cyan]/init[/cyan] (or [cyan]loca --init[/cyan]) to set up for "
        "your machine, [cyan]loca --pull <name>[/cyan], or drop a .gguf in "
        f"{resolve_models_dir(config.models_dir)}."
    )
    # Start the managed llama-server(s) now, at startup, instead of on first use:
    # spawning is non-blocking, so the REPL appears immediately while the model
    # loads in the background (which tiers preload is memory-aware — see
    # Agent.preload_local_models). Non-interactive runs skip this: run_turn
    # starts and waits for exactly what it needs anyway.
    # Adopt a warm server from a previous or parallel session, and reap any 20GB
    # orphan left behind by a hard kill, before deciding what to load.
    try:
        agent.llama.reap_or_adopt()
    except Exception as exc:
        console.print(f"[dim](could not check for existing model servers: {safe(exc)})[/dim]")
    preloaded = agent.preload_local_models() if not args.prompt else []
    model_line, needs_setup = _banner_model_line(agent, preloaded)

    if needs_setup and args.prompt:  # non-interactive can't recover from an empty state
        console.print(f"[red]{setup_hint}[/red]")
        return 1

    start = agent.hooks.run("SessionStart", payload={"workspace": str(agent.workspace)})
    if start.output:
        console.print(f"[dim][SessionStart hook]\n{safe(start.output)}[/dim]")

    try:
        if args.prompt:
            agent.main.emit_answer = False  # main() owns stdout; see above
            result = agent.run_turn(args.prompt)
            # Snapshot the one-shot turn too, so `loca --continue` can pick up an
            # investigation that started as `loca -p "..."`.
            sessions.autosave(agent)
            if result:
                sys.stdout.write(result.rstrip("\n") + "\n")
                sys.stdout.flush()
            # A turn that ran out of steps, was cancelled, or produced nothing is
            # not a success: it exited 0 before, so a script had no way to tell.
            if agent.main.incomplete:
                console.print(
                    "[yellow]The turn did not finish (step limit, cancellation, or an "
                    "empty answer). Exiting 2.[/yellow]"
                )
                return 2
            return 0

        console.print(
            Panel(
                BANNER.format(ver=__version__, model_line=model_line, ws=agent.workspace),
                border_style="cyan",
            )
        )
        if needs_setup:
            console.print(f"[yellow]{setup_hint}[/yellow]")
        _interactive(agent)
        return 0
    except KeyboardInterrupt:
        # Every turn path handles Esc/Ctrl-C itself, but a Ctrl-C landing anywhere
        # else (a slash command's own work, a permission prompt, model loading) used
        # to escape main() as a traceback and take the session with it.
        console.print("\n[dim]Bye.[/dim]")
        return 130
    finally:
        # Cancel first: otherwise worker threads grind through connection-refused
        # retries against servers this block is about to kill, and exit hangs.
        agent.request_cancel()
        agent.mcp.stop_all()
        agent.background.stop_all()
        agent.llama.stop_all()


if __name__ == "__main__":
    sys.exit(main())
