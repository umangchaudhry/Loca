"""Turn what Loca prints into structured events, without changing Loca.

``localagent`` writes everything through one Rich :class:`~rich.console.Console`
and asks questions through two call sites (``repl.select`` and
``rich.prompt.Prompt``). That is the whole surface this module adapts:

* :class:`EventConsole` is a Console that publishes instead of writing. Streamed
  answer text and streamed reasoning arrive as ``print(text, end="")`` and are
  told apart by the ``style="dim"`` the reasoning path passes; everything else is
  a finished line, classified by the Rich markup it was written with.
* :func:`wrap_registry` brackets tool execution so the UI gets real tool names,
  arguments, durations and results rather than parsed display strings.
* :func:`install_patches` routes permission asks and menus to the browser.

Nothing here is imported by ``localagent``; the patches apply to the UI process
only, which never runs the prompt_toolkit REPL they replace.
"""

from __future__ import annotations

import io
import itertools
import re
import threading
import time
from typing import Any

from rich.console import Console
from rich.text import Text

# A finished tool line the CLI prints ("→ read_file(agent.py)"), with an optional
# sub-agent indent and tag. Swallowed because wrap_registry reports the same call
# with its real arguments; without this the UI would show every tool twice.
_TOOL_CALL_LINE = re.compile(r"^\s*(?:\[\w+\]\s*)?→ [A-Za-z_][\w.-]*\(")
_TOOL_RESULT_LINE = re.compile(r"^\s*(?:\[\w+\]\s*)?⎿ ")

# Rich styles the CLI writes, mapped to the tone the UI colours a line with.
_TONES = (
    ("[red]", "error"),
    ("[yellow]", "warn"),
    ("[green]", "ok"),
    ("[cyan]", "accent"),
    ("[bold]", "strong"),
    ("[dim]", "muted"),
)


def _tone_of(markup: str) -> str:
    for token, tone in _TONES:
        if token in markup:
            return tone
    return "plain"


class _NullStatus:
    """Stands in for ``Console.status``: the browser renders the phase itself, and
    a Rich spinner writing escape codes into a StringIO helps nobody."""

    def __init__(self, console: "EventConsole", message: str):
        self._console = console
        self._message = message

    def start(self) -> None:
        self._console.publish("phase", phase="thinking", label=_plain(self._message))

    def stop(self) -> None:
        pass

    def update(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __enter__(self) -> "_NullStatus":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def _plain(markup: str) -> str:
    try:
        return Text.from_markup(markup).plain
    except Exception:
        return markup


class EventConsole(Console):
    """A Console whose output becomes events on a bus."""

    def __init__(self, bus: Any, width: int = 110):
        # A real file is required, and Rich must believe it is not a terminal so it
        # never emits ANSI or tries to move the cursor. The buffer is drained on
        # every render, so it cannot grow.
        self._sink = io.StringIO()
        super().__init__(
            file=self._sink,
            width=width,
            force_terminal=False,
            no_color=True,
            highlight=False,
            soft_wrap=True,
        )
        self.bus = bus
        # Set for one line after a tool finishes, so the CLI's "⎿ summary" line is
        # dropped in favour of the structured result wrap_registry already sent.
        self._swallow_next_result = threading.local()
        # Streamed text arrives a few characters at a time. One event per chunk
        # is thousands of SSE messages for a single answer, which also churns
        # the replay history — so they are coalesced into ~12 events a second.
        self._text_lock = threading.Lock()
        self._pending_text: list[tuple[str, str]] = []
        self._flusher = threading.Thread(target=self._flush_loop, daemon=True)
        self._flusher.start()

    # -- publishing -----------------------------------------------------
    def publish(self, kind: str, **data: Any) -> None:
        # Anything that is not streamed text has to appear after the text that
        # came before it, so the buffer is drained first.
        self.flush_text()
        self.bus.publish(kind, **data)

    def _queue_text(self, kind: str, text: str) -> None:
        with self._text_lock:
            self._pending_text.append((kind, text))

    def flush_text(self) -> None:
        with self._text_lock:
            pending, self._pending_text = self._pending_text, []
        if not pending:
            return
        # Runs of the same kind merge; a switch between answer and reasoning
        # starts a new event so the two never blur together.
        kind, chunk = pending[0][0], []
        for next_kind, text in pending:
            if next_kind != kind:
                self.bus.publish(kind, text="".join(chunk))
                kind, chunk = next_kind, []
            chunk.append(text)
        if chunk:
            self.bus.publish(kind, text="".join(chunk))

    def _flush_loop(self) -> None:
        while True:
            time.sleep(0.08)
            try:
                self.flush_text()
            except Exception:
                pass

    def _render(self, renderable: Any, **kwargs: Any) -> str:
        buf = io.StringIO()
        tmp = Console(
            file=buf, width=self.width, force_terminal=False, no_color=True, highlight=False
        )
        try:
            tmp.print(renderable, **{k: v for k, v in kwargs.items() if k != "end"})
        except Exception as exc:  # a renderable the UI must not die on
            return f"<unrenderable {type(renderable).__name__}: {exc}>"
        return buf.getvalue()

    # -- the one method localagent uses ---------------------------------
    def print(self, *objects: Any, **kwargs: Any) -> None:  # type: ignore[override]
        try:
            self._print(*objects, **kwargs)
        except Exception as exc:
            # Display must never take the turn down: that is the same promise the
            # CLI's markup-safety convention makes.
            self.bus.publish("line", text=f"[ui] display error: {exc}", tone="error")

    def _print(self, *objects: Any, **kwargs: Any) -> None:
        if not objects:
            # The CLI's "close the streamed line" newline: end the open text block.
            self.publish("break")
            return

        first = objects[0]
        streaming = kwargs.get("end") == "" and isinstance(first, str)
        if streaming:
            # Reasoning is the only streamed text written with a style; the answer
            # is written bare. That is what separates the two channels here.
            self._queue_text("reason" if kwargs.get("style") == "dim" else "delta", first)
            return

        for obj in objects:
            if isinstance(obj, str):
                markup = kwargs.get("markup", True)
                text = _plain(obj) if markup else obj
                tone = _tone_of(obj) if markup else "plain"
                if kwargs.get("style") == "dim" and tone == "plain":
                    tone = "muted"
            else:
                text = self._render(obj, **kwargs)
                tone = "panel"
            self._emit_line(text.rstrip("\n"), tone)

    def _emit_line(self, text: str, tone: str) -> None:
        if not text.strip():
            self.publish("break")
            return
        if _TOOL_CALL_LINE.match(text):
            return  # wrap_registry already reported this call
        if getattr(self._swallow_next_result, "on", False):
            self._swallow_next_result.on = False
            if _TOOL_RESULT_LINE.match(text):
                return
        self.publish("line", text=text, tone=tone)

    def expect_tool_result(self) -> None:
        self._swallow_next_result.on = True

    # -- things the CLI calls on a console ------------------------------
    def status(self, status: Any = "", **kwargs: Any) -> Any:  # type: ignore[override]
        return _NullStatus(self, status if isinstance(status, str) else str(status))

    def bell(self) -> None:  # type: ignore[override]
        self.publish("bell")


# ---------------------------------------------------------------------------
# Tool events


_lane_ids = itertools.count(1)
_lanes: dict[int, str] = {}
_lanes_lock = threading.Lock()


def _lane() -> str:
    """A stable id for the thread running this tool call.

    Sub-agents run in parallel threads, so tool activity from a fan-out interleaves;
    the UI needs to know which rows belong to the same worker."""
    ident = threading.get_ident()
    with _lanes_lock:
        if ident not in _lanes:
            _lanes[ident] = f"L{next(_lane_ids)}"
        return _lanes[ident]


class LaneTracker:
    """Which agent is doing what, right now.

    A fan-out runs sub-agents on parallel threads, so "what is happening" is not
    one line but several. The tool wrapper already knows which runner made each
    call, so the lanes fall out of the calls themselves — no hook into the agent
    loop needed."""

    def __init__(self, keep: int = 12):
        self._lock = threading.Lock()
        self._lanes: dict[str, dict[str, Any]] = {}
        self._keep = keep

    def start(self, lane: str, name: str, target: str, tag: str | None, depth: int) -> None:
        with self._lock:
            entry = self._lanes.setdefault(lane, {"lane": lane, "calls": 0})
            entry.update(
                tool=name, target=target, tag=tag, depth=depth,
                busy=True, since=time.time(), calls=entry["calls"] + 1,
                failed=False, ms=0,
            )

    def end(self, lane: str, name: str, ms: int, failed: bool) -> None:
        with self._lock:
            entry = self._lanes.get(lane)
            if entry is not None:
                entry.update(busy=False, tool=name, ms=ms, failed=failed, since=time.time())

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            lanes = sorted(
                self._lanes.values(), key=lambda e: (not e.get("busy"), -e.get("since", 0))
            )
        return lanes[: self._keep]

    def reset(self) -> None:
        with self._lock:
            self._lanes.clear()


def wrap_registry(
    agent: Any,
    bus: Any,
    console: EventConsole | None = None,
    on_call: Any = None,
    lanes: LaneTracker | None = None,
) -> None:
    """Report every tool call as a pair of events around the real execution."""
    registry = agent.registry
    original = registry.execute
    calls = itertools.count(1)

    def execute(name: str, args: dict[str, Any]) -> str:
        call_id = f"t{next(calls)}"
        runner = getattr(agent._tls, "runner", None)
        tag = getattr(runner, "tag", None) or getattr(runner, "label", None)
        started = time.monotonic()
        shown = _safe_args(args)
        if lanes is not None:
            lanes.start(_lane(), name, _target(shown), tag, getattr(runner, "depth", 0))
        if on_call is not None:
            try:
                on_call(name, args)
            except Exception:
                pass
        bus.publish(
            "tool_start",
            id=call_id,
            name=name,
            args=shown,
            lane=_lane(),
            agent=tag,
            depth=getattr(runner, "depth", 0),
        )
        result = ""
        failed = False
        try:
            result = original(name, args)
            return result
        except BaseException as exc:
            failed = True
            result = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            bus.publish(
                "tool_end",
                id=call_id,
                name=name,
                result=result if len(result) <= 4000 else result[:4000] + "\n… (truncated)",
                ms=int((time.monotonic() - started) * 1000),
                failed=failed,
                lane=_lane(),
            )
            if lanes is not None:
                lanes.end(_lane(), name, int((time.monotonic() - started) * 1000), failed)
            if console is not None:
                console.expect_tool_result()

    registry.execute = execute  # type: ignore[method-assign]


# The argument most worth showing on a one-line status row, in the order a tool
# is most likely to mean "what this call is about".
_TARGET_KEYS = ("command", "path", "file_path", "pattern", "query", "url", "task", "prompt")


def _target(args: dict[str, Any]) -> str:
    for key in _TARGET_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value.splitlines()[0][:80]
    return ""


def _safe_args(args: Any) -> dict[str, Any]:
    """Arguments trimmed to what a UI row can show (file bodies are huge)."""
    if not isinstance(args, dict):
        return {"value": str(args)[:500]}
    out: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str) and len(value) > 800:
            out[key] = value[:800] + f"… (+{len(value) - 800} chars)"
        elif isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        else:
            out[key] = str(value)[:800]
    return out


# ---------------------------------------------------------------------------
# Questions: permission asks and menus


class PromptChannel:
    """Asks the browser a question and blocks the agent thread on the answer."""

    def __init__(self, bus: Any):
        self.bus = bus
        self._lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}
        self._ids = itertools.count(1)
        # Set on the thread that is about to ask, so a permission ask carries the
        # message the CLI printed just above its menu.
        self._context = threading.local()

    def set_context(self, text: str | None) -> None:
        self._context.text = text

    def ask(self, form: str, title: str, **spec: Any) -> Any:
        """Publish a question and block until the browser answers it.

        ``form`` is the shape of the question ("select" or "text"). It is sent as
        ``form`` rather than ``kind`` because ``kind`` names the event type the
        browser routes on, and the two would collide."""
        prompt_id = f"p{next(self._ids)}"
        done = threading.Event()
        box: dict[str, Any] = {"value": None}
        with self._lock:
            self._pending[prompt_id] = {"event": done, "box": box}
        self.bus.publish(
            "prompt",
            id=prompt_id,
            form=form,
            title=title,
            context=getattr(self._context, "text", None),
            **spec,
        )
        try:
            # Wake periodically so a cancelled turn or a closed browser does not
            # leave this thread parked forever.
            while not done.wait(0.25):
                pass
        finally:
            with self._lock:
                self._pending.pop(prompt_id, None)
            self.bus.publish("prompt_done", id=prompt_id)
        return box["value"]

    def answer(self, prompt_id: str, value: Any) -> bool:
        with self._lock:
            entry = self._pending.get(prompt_id)
        if entry is None:
            return False
        entry["box"]["value"] = value
        entry["event"].set()
        return True

    def cancel_all(self) -> None:
        with self._lock:
            entries = list(self._pending.values())
        for entry in entries:
            entry["box"]["value"] = None
            entry["event"].set()

    @property
    def pending(self) -> list[str]:
        with self._lock:
            return list(self._pending)


class _AlwaysTTY:
    """stdin stand-in for the permission ask.

    ``PermissionManager._decide`` auto-denies when stdin is not a terminal — right
    for a piped CLI, wrong here, where the terminal the answer comes from is a
    browser. Swapped in only around that one call, and only when there is no real
    terminal; nothing else in this process reads stdin."""

    def __init__(self, real: Any):
        self._real = real

    def isatty(self) -> bool:
        return True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def install_patches(prompts: PromptChannel) -> None:
    """Point Loca's interactive call sites at the browser. Idempotent."""
    import sys

    from rich.prompt import Confirm, Prompt

    from localagent import permissions as perms
    from localagent import repl

    if getattr(repl, "_webui_patched", False):
        return

    def select(console: Any, title: str, options: list[str], default: int = 0) -> int | None:
        choice = prompts.ask(
            "select", str(title).strip(), options=[str(o) for o in options], default=default
        )
        if choice is None:
            return None
        try:
            index = int(choice)
        except (TypeError, ValueError):
            return None
        return index if 0 <= index < len(options) else None

    def prompt_ask(cls_or_prompt: Any = "", **kwargs: Any) -> str:
        title = _plain(str(cls_or_prompt)).strip() or "Input"
        answer = prompts.ask("text", title, default=kwargs.get("default") or "")
        return "" if answer is None else str(answer)

    def confirm_ask(cls_or_prompt: Any = "", **kwargs: Any) -> bool:
        title = _plain(str(cls_or_prompt)).strip() or "Confirm"
        default = bool(kwargs.get("default", True))
        answer = prompts.ask(
            "select", title, options=["Yes", "No"], default=0 if default else 1
        )
        return default if answer is None else answer == 0

    original_decide = perms.PermissionManager._decide

    def decide(self: Any, message: str, rule: str | None = None) -> tuple[bool, str | None]:
        prompts.set_context(_plain(message))
        real_stdin = sys.stdin
        swapped = not (hasattr(real_stdin, "isatty") and real_stdin.isatty())
        if swapped:
            sys.stdin = _AlwaysTTY(real_stdin)  # type: ignore[assignment]
        try:
            return original_decide(self, message, rule)
        finally:
            if swapped:
                sys.stdin = real_stdin  # type: ignore[assignment]
            prompts.set_context(None)

    repl.select = select  # type: ignore[assignment]
    Prompt.ask = classmethod(lambda cls, prompt="", **kw: prompt_ask(prompt, **kw))  # type: ignore[assignment]
    Confirm.ask = classmethod(lambda cls, prompt="", **kw: confirm_ask(prompt, **kw))  # type: ignore[assignment]
    perms.PermissionManager._decide = decide  # type: ignore[method-assign]
    repl._webui_patched = True
