"""Interactive REPL building blocks: slash-command autocomplete, an always-visible
mode toolbar, Shift+Tab mode cycling, and a live input area during a running turn
(type to queue the next message, Esc interrupts, Ctrl-C exits).

`cli._interactive` wires these together. Kept here so `cli.py` stays about commands.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
import _thread
from pathlib import Path
from types import SimpleNamespace

# Run "modes" cycled by Shift+Tab. Loca has two underlying concepts — the permission
# mode (ask/allowlist/auto) and plan mode — which we present as one cycle. allowlist
# stays reachable via /mode.
CYCLE = ["ask", "auto", "plan"]
_MODE_STYLE = {"ask": "ansiyellow", "auto": "ansired", "plan": "ansicyan", "allowlist": "ansigreen"}

# Built-in slash commands → one-line help, used for autocomplete.
BUILTIN_COMMANDS = {
    "help": "Show help",
    "init": "Download + configure models for this machine", "mode": "Set permission mode (ask/allowlist/auto)",
    "plan": "Toggle read-only plan mode", "effort": "Set effort (low/medium/high/max)",
    "route": "Set routing (manual/auto)", "tier": "Set the default model tier",
    "models": "List local models + tiers", "model": "Switch the model",
    "skills": "List skills", "tools": "List tools", "memory": "Show project memory",
    "commands": "List custom commands", "mcp": "List MCP servers", "agents": "List sub-agents",
    "doctor": "Diagnose model servers (memory, state, logs)",
    "hooks": "List configured lifecycle hooks",
    "todos": "Show the task checklist", "compact": "Summarize older turns",
    "undo": "Revert the last turn's file changes",
    "context": "Show context usage", "cost": "Show context usage",
    "save": "Save the conversation", "resume": "Resume a saved conversation",
    "sessions": "List saved conversations", "clear": "Clear the conversation",
    "exit": "Quit", "quit": "Quit",
}


def current_mode_label(agent) -> str:
    return "plan" if agent.plan_mode else agent.permissions.mode


def apply_mode(agent, mode: str) -> None:
    if mode == "plan":
        agent.set_plan_mode(True)
    else:
        if agent.plan_mode:
            agent.set_plan_mode(False)
        agent.permissions.set_mode(mode)


def cycle_mode(agent) -> str:
    cur = current_mode_label(agent)
    idx = CYCLE.index(cur) if cur in CYCLE else -1
    nxt = CYCLE[(idx + 1) % len(CYCLE)]
    apply_mode(agent, nxt)
    return nxt


# --- prompt_toolkit pieces (optional dependency) ---------------------------

def build_session(agent, console, *, input=None, output=None):
    """A configured PromptSession, or None if prompt_toolkit isn't available.

    ``input``/``output`` are prompt_toolkit overrides for tests (pipe input +
    dummy output let the turn-time bindings run headless).
    """
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.application.current import get_app
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.formatted_text import HTML
        from prompt_toolkit.formatted_text.html import html_escape
        from prompt_toolkit.history import FileHistory, InMemoryHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.keys import Keys
        from prompt_toolkit.layout.containers import HSplit, Window
        from prompt_toolkit.layout.dimension import Dimension
        from prompt_toolkit.layout.layout import Layout
        from prompt_toolkit.styles import Style
    except Exception:
        return None

    class InputSession(PromptSession):
        def _get_default_buffer_control_height(self) -> Dimension:
            # Override of a prompt_toolkit internal. The inline renderer always
            # extends the app to the bottom of the screen (renderer.py uses
            # max(min_available_height, ...)), and the stock implementation
            # returns an uncapped Dimension — so the input window absorbs every
            # spare row as a huge blank block between the input line and the
            # toolbar. Cap it at the wrapped content height so the toolbar hugs
            # the input; while the completion menu is open, reserve room for it
            # instead (the menu floats below the cursor inside this window).
            buff = self.default_buffer
            if buff.complete_state is not None and not get_app().is_done:
                return Dimension(min=self.reserve_space_for_menu)
            try:
                cols = max(20, get_app().output.get_size().columns - 2)
            except Exception:
                cols = 78
            lines = (buff.text or " ").splitlines() or [" "]
            rows = sum(len(line) // cols + 1 for line in lines)
            return Dimension(min=1, max=max(1, rows))

        def _create_layout(self):
            # Override of a prompt_toolkit internal. The renderer grants the
            # app every row from the cursor to the screen bottom (see above);
            # a flexible spacer above the stock layout soaks up that surplus,
            # pinning the input area to the terminal's bottom rows while the
            # transcript stays at the top — like Claude Code. Once output
            # fills the screen the surplus is zero and the input just trails
            # the transcript as before. preferred=0 keeps accepted ("done")
            # frames and CPR-less terminals compact, so no gap is ever left in
            # the transcript; the large weight outweighs the completion menu's
            # uncapped space reservation, which would otherwise float the
            # input to mid-screen while the menu is open.
            layout = super()._create_layout()
            spacer = Window(height=Dimension(preferred=0, weight=1000))
            return Layout(HSplit([spacer, layout.container]), layout.current_window)

    class LocaCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            word_before = text.split()[-1] if text.split() and not text.endswith(" ") else ""
            if word_before.startswith("@"):
                yield from self._paths(word_before[1:])
                return
            if not text.startswith("/") or " " in text:
                return  # only complete the command token itself
            word = text[1:]
            options = dict(BUILTIN_COMMANDS)
            for c in agent.commands.all():
                options[c.name] = c.description
            # Skills are slash-invocable too; commands above win on a name clash.
            for s in agent.skills.all():
                desc = s.description.strip().replace("\n", " ")
                options.setdefault(s.name, f"skill — {desc[:60]}" if desc else "skill")
            for name in agent.mcp.prompt_names():
                options.setdefault(name, "MCP prompt")
            for name, meta in sorted(options.items()):
                if name.startswith(word):
                    yield Completion(name, start_position=-len(word), display=f"/{name}",
                                     display_meta=meta)

        def _paths(self, partial: str):
            """Complete @mentions against the workspace, so attaching a file is typed
            once rather than remembered and retyped."""
            skip = {".git", "node_modules", "__pycache__", ".venv", ".pytest_cache", ".mypy_cache"}
            base = agent.workspace
            prefix = ""
            if "/" in partial:
                prefix, _, partial = partial.rpartition("/")
                base = base / prefix
                prefix += "/"
            try:
                entries = sorted(os.scandir(base), key=lambda e: (not e.is_dir(), e.name))
            except OSError:
                return
            for entry in entries:
                if entry.name.startswith(".") and not partial.startswith("."):
                    continue
                if entry.name in skip or not entry.name.startswith(partial):
                    continue
                suffix = "/" if entry.is_dir() else ""
                yield Completion(
                    prefix + entry.name + suffix,
                    start_position=-len(partial) - len(prefix),
                    display=entry.name + suffix,
                    display_meta="dir" if entry.is_dir() else "file",
                )

    def toolbar():
        # Rendered directly under the input line: the live bottom rule of the
        # input area (the rule above comes from _ruled_prompt in both the idle
        # and turn prompts), then the mode/hints info on its own line beneath
        # the rule. While a turn runs, the same toolbar shows a working
        # indicator and the turn-time keys instead.
        mode = current_mode_label(agent)
        style = _MODE_STYLE.get(mode, "ansiwhite")
        if live_input_active():
            # Escaped: the label carries a model-chosen tool name, and this is HTML.
            state = f"<ansimagenta>{html_escape(working_text())}</ansimagenta> · "
            hints = "enter queue · shift+tab cycle · esc interrupt · ctrl-c cancel"
        else:
            state = ""
            # Nothing is running at idle, so "esc interrupt" was advertising a key
            # that does nothing.
            hints = "shift+tab cycle · / commands · ctrl-c clear · enter send"
        notice = getattr(session.loca, "notice", "") if getattr(session, "loca", None) else ""
        if notice:
            hints = f"{notice} · {hints}"
        try:
            from prompt_toolkit.application.current import get_app

            width = get_app().output.get_size().columns
        except Exception:
            width = 80
        # Always on screen, as in the web UI's rail: how full the context is
        # decides when to /compact, and it was only visible by asking.
        try:
            pct = 100 * agent.context_chars() / max(1, agent.config.max_context_chars)
            ctx = f" · ctx {pct:.0f}%"
        except Exception:
            ctx = ""
        return HTML(
            f"<ansibrightblack>{'─' * width}</ansibrightblack>\n"
            f" {state}mode: <b><{style}>{mode}</{style}></b>{ctx}"
            f"<ansibrightblack> · {html_escape(hints)}</ansibrightblack>"
        )

    kb = KeyBindings()

    @kb.add("s-tab")
    def _(event):
        cycle_mode(agent)
        event.app.invalidate()  # refresh the toolbar

    @kb.add("escape", "enter")  # Alt/Option+Enter
    @kb.add("c-j")
    def _(event):
        event.current_buffer.insert_text("\n")

    @kb.add("enter", eager=True)
    def _(event):
        # Pasting or typing a code block shouldn't submit halfway through it: an odd
        # number of ``` fences means the block is still open.
        buf = event.current_buffer
        fences = sum(1 for line in buf.text.splitlines() if line.lstrip().startswith("```"))
        if fences % 2 == 1:
            buf.insert_text("\n")
            return
        buf.validate_and_handle()

    @kb.add("c-o")
    def _(event):
        # Toggle the model's thinking mid-session: it's the difference between
        # watching a weak model reason and drowning in it.
        agent.config.show_reasoning = not agent.config.show_reasoning
        session.loca.notice = (
            "thinking shown" if agent.config.show_reasoning else "thinking hidden"
        )
        event.app.invalidate()

    @kb.add(Keys.BracketedPaste)
    def _(event):
        # A big paste used to take over the screen and then get dumped verbatim into
        # the transcript. Collapse it to a placeholder and keep the text aside.
        data = event.data.replace("\r\n", "\n").replace("\r", "\n")
        loca = session.loca
        if len(data) > PASTE_COLLAPSE_CHARS or data.count("\n") >= PASTE_COLLAPSE_LINES:
            loca.pastes.append(data)
            marker = f"[pasted #{len(loca.pastes)}, {data.count(chr(10)) + 1} lines]"
            event.current_buffer.insert_text(marker)
        else:
            event.current_buffer.insert_text(data)

    @kb.add("c-d")
    def _(event):
        pass  # Ctrl-D does nothing (exit is Ctrl-C or /exit)

    # Bindings while a turn is running (passed per-call by _LiveTurn). Enter
    # queues the typed text as the next message instead of submitting; Esc
    # interrupts the turn; Shift+Tab still cycles mode (permission changes take
    # effect immediately, from the next tool gate onward).
    turn_kb = KeyBindings()

    @turn_kb.add("enter", eager=True)  # eager: beat the default accept binding
    def _(event):
        ctrl = _ACTIVE
        text = event.current_buffer.text
        if not isinstance(ctrl, _LiveTurn) or not text.strip():
            return
        ctrl.queued.append(text)
        ctrl.console.print(f"› (queued) {text}", style="dim", markup=False, highlight=False)
        event.current_buffer.reset()

    @turn_kb.add("c-s")
    def _(event):
        # Enter queues for the next turn; Ctrl-S hands the message to the turn
        # already running, so you can redirect it instead of interrupting and
        # starting over.
        ctrl = _ACTIVE
        text = event.current_buffer.text
        if not isinstance(ctrl, _LiveTurn) or not text.strip():
            return
        if ctrl.steer(text):
            ctrl.console.print(
                f"› (sent now) {text}", style="cyan", markup=False, highlight=False
            )
            event.current_buffer.reset()

    @turn_kb.add("escape", eager=True)  # eager: don't wait for an escape sequence
    def _(event):
        ctrl = _ACTIVE
        if isinstance(ctrl, _LiveTurn):
            ctrl.interrupt()

    @turn_kb.add("s-tab")
    def _(event):
        cycle_mode(agent)
        event.app.invalidate()

    @turn_kb.add("c-c", eager=True)  # eager: beat prompt_toolkit's default (exit)
    def _(event):
        # Ctrl-C is muscle memory for "stop this", and it used to quit Loca outright,
        # destroying an unsaved conversation. First press cancels the turn; a second
        # press within DOUBLE_TAP_SECONDS exits.
        ctrl = _ACTIVE
        if not isinstance(ctrl, _LiveTurn):
            return
        now = time.monotonic()
        if now - ctrl.last_ctrl_c < DOUBLE_TAP_SECONDS:
            ctrl.exit_requested = True
            event.app.exit()
            return
        ctrl.last_ctrl_c = now
        ctrl.interrupt(hint="ctrl-c again to quit Loca")

    @turn_kb.add("c-d")
    def _(event):
        pass

    @kb.add("c-c", eager=True)
    def _(event):
        # At idle: clear a typed line first (that is what the key means in a shell);
        # quit only on a second press with nothing to clear.
        buf = event.current_buffer
        loca = session.loca
        if buf.text:
            buf.reset()
            loca.notice = ""
            return
        now = time.monotonic()
        if now - getattr(loca, "ctrl_c_at", 0.0) < DOUBLE_TAP_SECONDS:
            event.app.exit(exception=KeyboardInterrupt())
            return
        loca.ctrl_c_at = now
        loca.notice = "ctrl-c again to quit"
        event.app.invalidate()

    # Blend into the terminal instead of prompt_toolkit's default grey blocks:
    # transparent backgrounds everywhere, dim meta text, and a reverse-video
    # highlight only on the currently-selected completion row.
    style = Style.from_dict({
        "placeholder": "ansibrightblack italic",
        "bottom-toolbar": "noreverse bg:default",
        "bottom-toolbar.text": "noreverse bg:default",
        "completion-menu": "bg:default",
        "completion-menu.completion": "bg:default",
        "completion-menu.completion.current": "reverse",
        "completion-menu.meta.completion": "bg:default fg:ansibrightblack",
        "completion-menu.meta.completion.current": "reverse",
        "scrollbar.background": "bg:default",
        "scrollbar.button": "bg:ansibrightblack",
    })
    # A file history so "what did I ask last time?" survives a restart. Falls back
    # to memory if ~/.loca isn't writable.
    try:
        history_path = Path.home() / ".loca" / "history"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history = FileHistory(str(history_path))
    except Exception:
        history = InMemoryHistory()
    session = InputSession(
        history=history,
        completer=LocaCompleter(),
        complete_while_typing=True,
        key_bindings=kb,
        bottom_toolbar=toolbar,
        style=style,
        input=input,
        output=output,
    )
    # prompt() kwargs persist on the session, so idle and turn prompts must
    # each re-pass their own key bindings every call; stash both sets here.
    session.loca = SimpleNamespace(
        idle_kb=kb, turn_kb=turn_kb, notice="", ctrl_c_at=0.0, pastes=[]
    )
    return session


# A paste bigger than either of these is collapsed to a placeholder in the input line
# and expanded again on submit (expand_pastes).
PASTE_COLLAPSE_CHARS = 800
PASTE_COLLAPSE_LINES = 10


def expand_pastes(session, text: str) -> str:
    """Put collapsed paste bodies back before the model sees the message."""
    loca = getattr(session, "loca", None) if session is not None else None
    if loca is None or not getattr(loca, "pastes", None):
        return text
    for index, body in enumerate(loca.pastes, start=1):
        marker = f"[pasted #{index}, {body.count(chr(10)) + 1} lines]"
        text = text.replace(marker, body)
    loca.pastes.clear()
    return text


# Dim guide text shown inside the empty input line (vanishes on first keystroke).
PLACEHOLDER = "Describe a task or ask a question · / for commands · @file to attach"


def _ruled_prompt():
    """Prompt message with the input area's top rule baked in. It must be part
    of the prompt (not printed): the layout spacer pins the input to the bottom
    of the screen, which a printed rule couldn't follow, and streamed output
    during a turn would scroll one away. With the toolbar's rule below, the
    input area reads as its own box wherever it sits."""
    try:
        from prompt_toolkit.application.current import get_app

        width = get_app().output.get_size().columns
    except Exception:
        width = 80
    return [
        ("fg:ansibrightblack", "─" * width + "\n"),
        ("bold", "› "),
    ]


def prompt_area(session, console, default: str = "") -> str:
    """Prompt for input pinned to the bottom of the terminal.

    A one-line input area between two horizontal rules, with a mode/hints info
    line beneath: the top rule comes from the prompt message (_ruled_prompt),
    the bottom rule plus info line from the toolbar. A flexible spacer inside
    the session's layout (InputSession._create_layout) pushes the whole area to
    the terminal's bottom rows while the transcript stays at the top — like
    Claude Code — and collapses once output fills the screen. The accepted
    frame keeps only rule + entered text beside the transcript, so scrollback
    stays gap-free. An empty input shows dim placeholder text as a guide. The
    toolbar vanishes when the prompt returns, so a closing rule is printed
    (also on Ctrl-C) to keep the separation in the transcript.

    ``default`` pre-fills the input line (a draft typed while the previous turn
    was running carries over instead of being lost).
    """
    rule = "─" * console.width
    console.print()
    app = getattr(session, "app", None)
    if app is not None:
        app.erase_when_done = False  # keep the entered text in the transcript
    kwargs = {"default": default}
    loca = getattr(session, "loca", None)
    if loca is not None:
        kwargs["key_bindings"] = loca.idle_kb  # turn prompts overwrote these
    try:
        return session.prompt(
            _ruled_prompt,
            prompt_continuation="  ",
            placeholder=[("class:placeholder", PLACEHOLDER)],
            **kwargs,
        )
    finally:
        console.print(rule, style="dim", markup=False, highlight=False)


# --- run a turn with Esc-to-interrupt / Ctrl-C-to-exit ---------------------

class ReplExit(Exception):
    """Raised to quit the REPL (Ctrl-C during a turn)."""


# Controller for the turn currently running (or None) — a _LiveTurn when the
# input area stays live, else a _TurnInterrupt (raw-listener fallback). Interactive
# prompts mid-turn (permission asks, plan approval) call suspend_interrupt() so
# they can read stdin without fighting whichever controller owns it.
_ACTIVE = None


def live_input_active() -> bool:
    """True while a turn runs with the live input area (used e.g. to skip the
    Rich status spinner, whose cursor games would fight the prompt renderer)."""
    return isinstance(_ACTIVE, _LiveTurn)


def active_interrupt():
    return _ACTIVE


@contextlib.contextmanager
def suspend_interrupt():
    """Pause Esc/Ctrl-C capture and restore normal terminal input so code can
    prompt the user mid-turn. A no-op when no turn-interrupt is active."""
    ctrl = _ACTIVE
    if ctrl is None:
        yield
        return
    ctrl.pause()
    try:
        yield
    finally:
        ctrl.resume()


class _TurnInterrupt:
    """Captures Esc (interrupt) / Ctrl-C (exit) on stdin during a turn by putting
    the terminal in raw input mode and reading keys on a background thread. Can be
    paused (restoring normal terminal) while other code needs to prompt the user."""

    def __init__(self, fd, old_attrs, on_cancel=None):
        import termios

        self.on_cancel = on_cancel
        self._termios = termios
        self.fd = fd
        self.old = old_attrs
        self.stop = threading.Event()
        self.paused = threading.Event()
        self.action = None

    def set_raw(self):
        t = self._termios
        new = t.tcgetattr(self.fd)
        new[3] &= ~(t.ICANON | t.ECHO | t.ISIG)  # raw input, normal output
        t.tcsetattr(self.fd, t.TCSANOW, new)

    def set_cooked(self):
        self._termios.tcsetattr(self.fd, self._termios.TCSADRAIN, self.old)

    def pause(self):
        self.paused.set()
        self.set_cooked()  # hand the keyboard to a normal prompt

    def resume(self):
        self.set_raw()
        self.paused.clear()

    def listen(self):
        import select

        while not self.stop.is_set():
            if self.paused.is_set():
                time.sleep(0.03)
                continue
            try:
                if not select.select([sys.stdin], [], [], 0.1)[0]:
                    continue
                if self.paused.is_set() or self.stop.is_set():
                    continue  # a prompt just started — leave the byte for it
                ch = os.read(self.fd, 1)
            except Exception:
                return
            if not ch:
                return
            if ch == b"\x1b":  # Esc — drain any trailing escape sequence, then interrupt
                while select.select([sys.stdin], [], [], 0.0)[0]:
                    try:
                        os.read(self.fd, 1)
                    except Exception:
                        break
                self.action = "interrupt"
                if self.on_cancel is not None:
                    try:
                        self.on_cancel()
                    except Exception:
                        pass
                _thread.interrupt_main()
                return
            if ch == b"\x03":  # Ctrl-C
                self.action = "exit"
                _thread.interrupt_main()
                return


def run_turn_interruptible(run_fn, console, on_cancel=None) -> str:
    """Run ``run_fn()`` (a turn) so Esc interrupts it and Ctrl-C exits. Returns
    'ok' or 'interrupted'; raises ReplExit on Ctrl-C. Plain call when not a TTY.

    This is the fallback path (no prompt_toolkit, or no TTY); with a live
    session, run_turn_live keeps the input area interactive instead."""
    global _ACTIVE
    try:
        import termios
    except Exception:
        termios = None

    if termios is None or not sys.stdin.isatty():
        run_fn()
        return "ok"

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    ctrl = _TurnInterrupt(fd, old, on_cancel=on_cancel)
    _ACTIVE = ctrl
    try:
        ctrl.set_raw()
        threading.Thread(target=ctrl.listen, daemon=True).start()
        run_fn()
        ctrl.stop.set()
        return "ok"
    except KeyboardInterrupt:
        ctrl.stop.set()
        if ctrl.action == "exit":
            raise ReplExit()
        console.print("\n[yellow]⎿ Interrupted.[/yellow]")
        return "interrupted"
    finally:
        ctrl.stop.set()
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception:
            pass
        _ACTIVE = None


# --- live input area during a turn ------------------------------------------
#
# The turn runs on a worker thread while the main thread keeps a prompt_toolkit
# prompt on screen: the input line and mode toolbar stay visible, typing queues
# the next message, Shift+Tab cycles mode, Esc interrupts, Ctrl-C exits. The
# worker's output is routed above the prompt via prompt_toolkit's StdoutProxy.

TURN_PLACEHOLDER = "✻ working — type to queue, ctrl-s to send now"

# How long a second Ctrl-C still counts as "I meant it" (quit rather than cancel).
DOUBLE_TAP_SECONDS = 2.0


# Live state of the running turn, rendered into the toolbar twice a second (and
# into the web UI's status line). Plain attribute writes from the worker thread:
# the GIL makes them atomic, and a stale read is worth less than a lock on the
# hot path.
#
# ``phase`` is one of: "reading" (the server is processing new prompt tokens —
# on a long context this is the longest silent stretch), "thinking", "writing"
# (answer text), "calling" (a tool call's arguments are being generated), or
# "running" (a tool is executing). ``prefill`` / ``tool`` / ``tool_chars`` detail
# the reading and calling phases; ``gen_tps`` / ``prompt_tps`` are the server's
# own measured speeds from the last request, when it reports them.
TURN = SimpleNamespace(
    started=0.0, phase="", tokens=0, prefill=None, tool="", tool_chars=0,
    gen_tps=None, prompt_tps=None,
)


def turn_begin() -> None:
    TURN.started = time.monotonic()
    TURN.tokens = 0
    TURN.gen_tps = TURN.prompt_tps = None
    turn_phase("thinking")


def turn_phase(phase: str, tool: str = "") -> None:
    TURN.phase = phase
    TURN.prefill = None
    TURN.tool = tool
    TURN.tool_chars = 0


def turn_tokens(delta: int) -> None:
    TURN.tokens += max(0, delta)


def turn_progress(event: dict) -> None:
    """Fold one ``LLMClient`` progress event into the turn state."""
    kind = event.get("kind")
    if kind == "prefill":
        done, total = int(event.get("done") or 0), int(event.get("total") or 0)
        if total and done < total:
            TURN.phase, TURN.prefill = "reading", (done, total)
        elif TURN.phase == "reading":
            turn_phase("thinking")  # prompt read; the first token is next
    elif kind == "tool":
        name = str(event.get("name") or "")
        chars = int(event.get("chars") or 0)
        if TURN.phase != "calling" or TURN.tool != name:
            turn_phase("calling", tool=name)
        TURN.tokens += max(0, (chars - TURN.tool_chars) // 4)
        TURN.tool_chars = chars
    elif kind == "timings":
        if event.get("gen_tps") and (event.get("gen_tokens") or 0) >= 8:
            TURN.gen_tps = float(event["gen_tps"])  # too few tokens → noise
        if event.get("prompt_tps"):
            TURN.prompt_tps = float(event["prompt_tps"])


def _k(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def turn_label(turn=TURN) -> str:
    """What the model is doing right now, in a few words ("reading 1.2k/2.6k
    tok", "writing run_shell · 3.2k chars"). Shared by the CLI toolbar and the
    web UI so both tell the same story."""
    phase = turn.phase or "working"
    tool = getattr(turn, "tool", "")
    if phase == "reading":
        prefill = getattr(turn, "prefill", None)
        return f"reading {_k(prefill[0])}/{_k(prefill[1])} tok" if prefill else "reading"
    if phase == "calling":
        chars = getattr(turn, "tool_chars", 0)
        name = tool or "tool call"
        return f"writing {name} · {_k(chars)} chars" if chars else f"writing {name}"
    if phase == "running":
        return f"running {tool}" if tool else "running"
    return phase


def working_text(turn=TURN, now: float | None = None) -> str:
    """"✻ thinking · 12s · 180 tok · 7 tok/s" — the answer to "is it alive?".

    Local models take tens of seconds per response, and the Rich spinner is
    unreachable while the live input area owns the screen, so without this the
    terminal simply looks frozen."""
    if not turn.started:
        return "✻ working"
    elapsed = max(0.0, (now if now is not None else time.monotonic()) - turn.started)
    parts = [f"✻ {turn_label(turn)}", f"{int(elapsed)}s"]
    if turn.tokens:
        parts.append(f"{turn.tokens} tok")
        # The server's measured generation speed when known: tokens over the
        # whole turn's wall time counts prefill and tool runs against it.
        rate = getattr(turn, "gen_tps", None) or turn.tokens / max(elapsed, 0.5)
        parts.append(f"{rate:.0f} tok/s")
    return " · ".join(parts)

_TURN_DONE = "__loca_turn_done__"
_TURN_SUSPEND = "__loca_turn_suspend__"


class _CompleteLineWriter:
    """File adapter that forwards only complete lines while a prompt is on screen.

    StdoutProxy force-flushes partial lines on flush(), and every flush repaints
    the prompt below the cursor — Rich's flush-per-token streaming would leave
    the repaint starting mid-line and shred the layout. Holding the tail until
    its newline arrives keeps repaints line-aligned (output appears line by
    line). With no app running (prompt suspended for a permission ask) it
    passes everything straight through, so promptless questions like
    "…[y/n/a] (n): " stay visible.
    """

    def __init__(self, proxy):
        self.proxy = proxy
        self._tail = ""
        self._lock = threading.Lock()

    def _app_running(self) -> bool:
        try:
            app = self.proxy.app_session.app
            return app is not None and app.is_running
        except Exception:
            return False

    def write(self, data: str) -> int:
        with self._lock:
            self._tail += data
        return len(data)

    def flush(self) -> None:
        with self._lock:
            if self._app_running():
                text, nl, tail = self._tail.rpartition("\n")
                out = text + nl
                self._tail = tail
                # A single line that never ends its paragraph: push it through
                # rather than holding output hostage (costs one mid-line repaint).
                if len(self._tail) > 4096:
                    out += self._tail
                    self._tail = ""
            else:
                out, self._tail = self._tail, ""
            if out:
                self.proxy.write(out)
            self.proxy.flush()

    def close_tail(self) -> None:
        with self._lock:
            if self._tail:
                self.proxy.write(self._tail + "\n")
                self._tail = ""
            self.proxy.flush()

    def isatty(self) -> bool:
        return self.proxy.isatty()

    def fileno(self) -> int:
        return self.proxy.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self.proxy, "encoding", "utf-8")


class _LiveTurn:
    """Keeps the input area alive while a turn runs on a worker thread.

    Main thread: run() drives the turn-mode prompt. Worker thread: the turn
    itself. pause()/resume() hand stdin to mid-turn prompts (permission asks,
    plan approval) — the same contract as _TurnInterrupt, so callers of
    suspend_interrupt() work with either controller.
    """

    def __init__(self, session, console, on_cancel=None, on_steer=None):
        self.session = session
        self.console = console
        # Called by Ctrl-S to hand a message to the running turn; None when the
        # caller has nothing to steer (the fallback path has no live input).
        self.on_steer = on_steer
        self.queued: list[str] = []  # messages typed while the turn ran
        self.draft = ""  # unsubmitted input text, carried into the next prompt
        self.status = "ok"
        self.done = threading.Event()
        self.abandoned = False  # main thread left (Ctrl-C) — stop waiting on it
        self.interrupted = False
        self.exit_requested = False  # ctrl-c pressed twice: quit after this turn
        self.last_ctrl_c = 0.0
        # Called on interrupt so the session can stop its sub-agents too: the async
        # exception only ever reached the thread running the turn, and a fan-out
        # kept every worker going.
        self.on_cancel = on_cancel
        self.worker: threading.Thread | None = None
        self._suspend_lock = threading.Lock()  # serialize concurrent pause()rs
        self._suspend_req = threading.Event()
        self._granted = threading.Event()
        self._released = threading.Event()
        self._main_ack = threading.Event()  # main thread saw `done` and left run()

    def steer(self, text: str) -> bool:
        if self.on_steer is None or self.done.is_set():
            return False
        try:
            return bool(self.on_steer(text))
        except Exception:
            return False

    # -- worker side -------------------------------------------------------
    def start(self, run_fn) -> None:
        def work():
            try:
                run_fn()
            except KeyboardInterrupt:
                self.status = "interrupted"
                self.console.print("\n[yellow]⎿ Interrupted.[/yellow]")
            except Exception as exc:  # mirror the REPL loop's error report
                self.status = "error"
                from .display import err_line

                self.console.print(err_line(exc))
            finally:
                self.done.set()
                # Keep nudging until the main thread confirms: a single nudge
                # can fall in the gap before the prompt app has started running,
                # and then nothing would ever end the prompt.
                while not self._main_ack.wait(0.05):
                    if self.abandoned:
                        break
                    self._nudge(_TURN_DONE)

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def pause(self) -> None:
        """Hand stdin to the calling (worker) thread: exit the prompt app and
        wait until the main thread confirms the terminal is free."""
        self._suspend_lock.acquire()
        self._suspend_req.set()
        while not self._granted.wait(0.05):
            if self.abandoned:
                break  # main thread is gone (exiting) — don't wait forever
            self._nudge(_TURN_SUSPEND)
        self._granted.clear()

    def resume(self) -> None:
        self._released.set()
        self._suspend_lock.release()

    def _nudge(self, result: str) -> None:
        """Ask the prompt app (if running) to exit with ``result``."""
        app = getattr(self.session, "app", None)
        if app is None:
            return
        try:
            if app.is_running and app.loop is not None:
                app.loop.call_soon_threadsafe(self._exit_app, app, result)
        except Exception:
            pass

    @staticmethod
    def _exit_app(app, result: str) -> None:
        try:
            if app.is_running:
                app.exit(result=result)
        except Exception:
            pass

    def interrupt(self, hint: str = "esc again to force") -> None:
        """Stop the turn but keep the session (called from a key binding).

        A worker blocked reading the model socket cannot see an async exception until
        the next token arrives, so a second press escalates: the in-flight HTTP
        response is closed, which unblocks the read immediately."""
        if self.worker is None or not self.worker.is_alive():
            return
        if self.interrupted:  # second press: stop waiting politely
            from . import streams

            closed = streams.cancel_all()
            self.console.print(
                f"[yellow]⎿ Forcing the model request to stop ({closed} closed)…[/yellow]"
                if closed
                else "[yellow]⎿ Still stopping…[/yellow]"
            )
            self._raise_in_worker()
            return
        self.interrupted = True
        if self.on_cancel is not None:
            try:
                self.on_cancel()
            except Exception:
                pass
        if self.queued:
            self.console.print(
                f"(discarded {len(self.queued)} queued message(s))",
                style="dim", markup=False, highlight=False,
            )
            self.queued.clear()
        self.console.print(f"[yellow]⎿ Interrupting… ({hint})[/yellow]")
        self._raise_in_worker()

    def _raise_in_worker(self) -> None:
        """Asynchronously raise KeyboardInterrupt in the worker thread. Takes
        effect at the next bytecode boundary — a blocking model read may defer
        it until the next token arrives."""
        import ctypes

        t = self.worker
        if t is not None and t.ident is not None and t.is_alive():
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_long(t.ident), ctypes.py_object(KeyboardInterrupt)
            )

    # -- main-thread side ----------------------------------------------------
    def run(self) -> None:
        """Drive the turn-mode prompt until the worker finishes. Raises ReplExit
        on Ctrl-C (exit Loca, matching the fallback path's behavior)."""
        while True:
            if self._suspend_req.is_set():
                self._suspend_req.clear()
                self._granted.set()  # terminal is free (no app running here)
                self._released.wait()
                self._released.clear()
                continue
            if self.done.is_set():
                break
            try:
                self._prompt_once()
            except KeyboardInterrupt:  # a raw Ctrl-C that reached the prompt app
                self.abandoned = True
                self._main_ack.set()
                self._raise_in_worker()
                raise ReplExit()
            if self.exit_requested:  # ctrl-c twice
                self.abandoned = True
                self._main_ack.set()
                self._raise_in_worker()
                raise ReplExit()
        self._main_ack.set()
        if self.worker is not None:
            self.worker.join(timeout=5)

    def _prompt_once(self) -> None:
        loca = self.session.loca
        self.session.app.erase_when_done = True  # the working prompt is transient
        try:
            self.session.prompt(
                _ruled_prompt,
                prompt_continuation="  ",
                placeholder=[("class:placeholder", TURN_PLACEHOLDER)],
                key_bindings=loca.turn_kb,
                default=self.draft,
                refresh_interval=0.5,  # so the toolbar's clock actually moves
            )
        finally:
            self.session.app.erase_when_done = False
            self.draft = self.session.default_buffer.text


def run_turn_live(session, run_fn, console, on_cancel=None, on_steer=None) -> _LiveTurn | None:
    """Run a turn with the input area kept live: output streams above the
    prompt, typing queues messages, Shift+Tab changes mode, Esc interrupts,
    Ctrl-C exits (ReplExit). Returns the finished _LiveTurn (.queued / .draft /
    .status), or None when the fallback path ran (no session / no TTY)."""
    global _ACTIVE
    if session is None or getattr(session, "loca", None) is None or not sys.stdin.isatty():
        run_turn_interruptible(run_fn, console, on_cancel=on_cancel)
        return None

    from prompt_toolkit.patch_stdout import StdoutProxy

    proxy = StdoutProxy(raw=True)
    writer = _CompleteLineWriter(proxy)
    turn_begin()
    ctrl = _LiveTurn(session, console, on_cancel=on_cancel, on_steer=on_steer)
    old_out, old_err = sys.stdout, sys.stderr
    _ACTIVE = ctrl
    sys.stdout = writer  # Rich resolves sys.stdout dynamically → output goes
    sys.stderr = writer  # above the live prompt from any thread
    try:
        ctrl.start(run_fn)
        ctrl.run()
        return ctrl
    finally:
        _ACTIVE = None
        sys.stdout, sys.stderr = old_out, old_err
        try:
            writer.close_tail()
            proxy.close()
        except Exception:
            pass


# --- inline arrow-key selection (used for plan approval) -------------------

def _select_text_fallback(console, title, options, default):
    console.print(title)
    for idx, label in enumerate(options):
        console.print(f"  {idx + 1}. {label}")
    try:
        from rich.prompt import Prompt

        raw = Prompt.ask("  Choose", default=str(default + 1)).strip()
        n = int(raw) - 1
        return n if 0 <= n < len(options) else None
    except Exception:
        return None


def select(console, title, options, default=0):
    """Inline arrow-key menu (↑/↓ + Enter; Esc cancels). Returns the chosen index,
    or None if cancelled. Falls back to a numbered prompt without prompt_toolkit.

    Call inside suspend_interrupt() so the Esc listener doesn't eat the keys.
    """
    try:
        from prompt_toolkit.application import Application
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Layout
        from prompt_toolkit.layout.containers import Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.styles import Style
    except Exception:
        return _select_text_fallback(console, title, options, default)

    state = {"i": max(0, min(default, len(options) - 1))}

    def render():
        rows = [("bold", f"{title}\n")]
        for idx, label in enumerate(options):
            marker, style = ("❯ ", "class:cur") if idx == state["i"] else ("  ", "")
            rows.append((style, f" {marker}{label}\n"))
        return rows

    kb = KeyBindings()

    @kb.add("up")
    @kb.add("c-p")
    def _(event):
        state["i"] = (state["i"] - 1) % len(options)

    @kb.add("down")
    @kb.add("c-n")
    def _(event):
        state["i"] = (state["i"] + 1) % len(options)

    @kb.add("enter")
    def _(event):
        event.app.exit(result=state["i"])

    @kb.add("c-c")
    @kb.add("escape")
    def _(event):
        event.app.exit(result=None)

    window = Window(
        FormattedTextControl(render, focusable=True),
        height=len(options) + 1,
        always_hide_cursor=True,
    )
    app = Application(
        layout=Layout(window),
        key_bindings=kb,
        full_screen=False,
        mouse_support=False,
        style=Style.from_dict({"cur": "reverse"}),
    )
    return app.run()
