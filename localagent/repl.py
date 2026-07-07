"""Interactive REPL building blocks: slash-command autocomplete, an always-visible
mode toolbar, Shift+Tab mode cycling, and Esc-to-interrupt during a running turn.

`cli._interactive` wires these together. Kept here so `cli.py` stays about commands.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
import _thread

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
    "todos": "Show the task checklist", "compact": "Summarize older turns",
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

def build_session(agent, console):
    """A configured PromptSession, or None if prompt_toolkit isn't available."""
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.application.current import get_app
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.formatted_text import HTML
        from prompt_toolkit.history import InMemoryHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout.dimension import Dimension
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

    class SlashCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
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

    def toolbar():
        # Rendered directly under the input line: the live bottom rule of the
        # input area (prompt_area prints the rule above), then the mode/hints
        # info on its own line beneath the rule.
        mode = current_mode_label(agent)
        style = _MODE_STYLE.get(mode, "ansiwhite")
        hints = "shift+tab cycle · esc interrupt · ctrl-c exit · / commands"
        try:
            from prompt_toolkit.application.current import get_app

            width = get_app().output.get_size().columns
        except Exception:
            width = 80
        return HTML(
            f"<ansibrightblack>{'─' * width}</ansibrightblack>\n"
            f" mode: <b><{style}>{mode}</{style}></b>"
            f"<ansibrightblack> · {hints}</ansibrightblack>"
        )

    kb = KeyBindings()

    @kb.add("s-tab")
    def _(event):
        cycle_mode(agent)
        event.app.invalidate()  # refresh the toolbar

    @kb.add("c-d")
    def _(event):
        pass  # Ctrl-D does nothing (exit is Ctrl-C or /exit)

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
    return InputSession(
        history=InMemoryHistory(),
        completer=SlashCompleter(),
        complete_while_typing=True,
        key_bindings=kb,
        bottom_toolbar=toolbar,
        style=style,
    )


# Dim guide text shown inside the empty input line (vanishes on first keystroke).
PLACEHOLDER = "Describe a task or ask a question · / for commands · @file to attach"


def prompt_area(session, console) -> str:
    """Prompt for input between two horizontal rules, so where to type is obvious.

    While typing: a printed rule above the input line, then the mode toolbar
    beneath rendering the rule below plus a mode/hints info line — a one-line
    input area. An empty input shows dim placeholder text as a guide. No side
    walls or corners — nothing to misalign on wrap or resize. The input flows
    with the conversation (no forced pinning: an escape-pinned prompt overflowed
    the window on big terminals) and sits at the bottom naturally once output
    fills the screen. The toolbar vanishes when the prompt returns, so a closing
    rule is printed (also on Ctrl-C) to keep the separation in the transcript.
    """
    rule = "─" * console.width
    console.print()
    console.print(rule, style="dim", markup=False, highlight=False)
    try:
        return session.prompt(
            [("bold", "› ")],
            prompt_continuation="  ",
            placeholder=[("class:placeholder", PLACEHOLDER)],
        )
    finally:
        console.print(rule, style="dim", markup=False, highlight=False)


# --- run a turn with Esc-to-interrupt / Ctrl-C-to-exit ---------------------

class ReplExit(Exception):
    """Raised to quit the REPL (Ctrl-C during a turn)."""


# Interrupt controller for the turn currently running (or None). Interactive
# prompts mid-turn (permission asks, plan approval) call suspend_interrupt() so
# they can read stdin without fighting the Esc listener.
_ACTIVE = None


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

    def __init__(self, fd, old_attrs):
        import termios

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
                _thread.interrupt_main()
                return
            if ch == b"\x03":  # Ctrl-C
                self.action = "exit"
                _thread.interrupt_main()
                return


def run_turn_interruptible(run_fn, console) -> str:
    """Run ``run_fn()`` (a turn) so Esc interrupts it and Ctrl-C exits. Returns
    'ok' or 'interrupted'; raises ReplExit on Ctrl-C. Plain call when not a TTY."""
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
    ctrl = _TurnInterrupt(fd, old)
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
