"""The agent loop and session.

* :class:`AgentRunner` owns one conversation: it sends the message window + tool
  schemas to a model (chosen by tier), runs any tool calls, and repeats.
* :class:`Agent` is the session/core: it wires up shared services (tools,
  permissions, skills, model registry, router), runs the interactive turn on a
  main runner, and spawns sub-agents on demand.
"""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown

from .agentdefs import AgentDefManager
from .background import BackgroundManager
from .checkpoints import CheckpointStore
from .commands import CommandManager
from .config import Config, EFFORT_PROFILES
from .display import safe
from .hooks import HookManager
from .llm import ModelRegistry, reasoning_content_of
from .mdstream import MarkdownStream
from .mcp import MCPManager
from .permissions import PermissionManager, can_ask_user
from .prompts import build_named_subagent_prompt, build_subagent_prompt, build_system_prompt
from .reasoning import ReasoningFilter, strip_reasoning, strip_reasoning_tags
from .routing import Router
from .localmodels import reasoning_request
from .toolcalls import merge_tool_calls, recover_tool_calls, strip_tool_call_text
from .servers import LlamaServerManager
from .skills import SkillManager
from .tools import ToolContext, build_registry

# Bounded in-turn self-recovery: how many times a turn may (a) ask the model to
# continue a response that hit the max_tokens limit (finish_reason "length"),
# and (b) feed a failed server call back to the model so it can retry differently
# (e.g. llama.cpp's 500 when a huge tool call gets truncated mid-JSON).
MAX_CONTINUATIONS = 3
MAX_API_RECOVERIES = 2
# How many times a turn may nudge a model that answered with nothing at all.
MAX_EMPTY_NUDGES = 1
# How many times a turn may restart a dead model server and retry the same step.
MAX_SERVER_RECOVERIES = 1
# A model repeating one exact tool call is stuck, not working. At the first count
# it is told so; at the second the turn ends (with a summary) — the step budget is
# a check-in rather than a wall now, so this is what stops a real runaway.
REPEAT_NUDGE_AT = 3
REPEAT_STOP_AT = 6
# Tools whose whole job is to be asked again until something changes.
POLLING_TOOLS = frozenset({"check_background"})
# Sentinel step budget for "keep going, don't ask again this turn".
UNLIMITED_STEPS = 10**9

WRAP_UP_PROMPT = (
    "[Loca] {reason}. Do not call any tools now. Reply to the user with a short "
    "progress report: what is done, what remains, and the next step you would "
    "take — so they can tell you to continue."
)

# Starting guess for characters-per-token, refined per tier from server usage
# stats (Agent.chars_per_token). Prose runs ~4; code and diffs run denser.
DEFAULT_CHARS_PER_TOKEN = 4.0

# Mid-turn pruning (see AgentRunner._ensure_room): how many of the most recent tool
# results are always kept verbatim, the size below which pruning isn't worth it, and
# the sentinel that marks an already-pruned result.
PRUNE_KEEP_RECENT_TOOLS = 4
PRUNE_MIN_CHARS = 500
PRUNED_PREFIX = "[pruned to save context"

# When the window (or a pruning pass) has to reclaim space, reclaim down to this
# fraction of the budget rather than to the budget itself. Every request in a turn
# shares a prompt PREFIX, and llama.cpp only reuses its cache while that prefix is
# byte-identical: trimming the minimum means trimming again next step, which moves
# the prefix again and re-processes the whole prompt every single step (30-50s on a
# 30B model at 15k+ tokens). Reclaiming with headroom means many steps in a row send
# the same prefix and pay only for their new tokens.
WINDOW_REFILL = 0.6

# Compaction asks a small local model to compress the session. A fixed template
# beats "be concise but complete": weak models fill in headings reliably, and the
# agent then reads back state it can act on instead of a shapeless paragraph.
SUMMARY_PROMPT = """\
You are compressing an AI coding session so the agent can continue with less \
context. Fill in EXACTLY this template. Keep every heading, write "none" where a \
section is empty, and add no commentary before or after.

## Goal
## Decisions made
## Files read or changed (path — what changed, current state)
## Key facts (paths, commands, versions, exact error messages)
## Pending work
## Next step
"""


class AgentRunner:
    """One conversation against a chosen model tier."""

    def __init__(
        self,
        core: "Agent",
        tier: str,
        system: str,
        label: str | None = None,
        depth: int = 0,
        tag: str | None = None,
        allowed_tools: list[str] | None = None,
    ):
        self.core = core
        self.tier = tier
        self.label = label  # None for the main agent; "sub:<tier>" for sub-agents
        self.depth = depth  # nesting level (0 = main)
        self.tag = tag  # short id for parallel sub-agents, e.g. "A1"
        self.allowed_tools = allowed_tools  # None => all tools
        self.messages: list[dict[str, Any]] = []
        # The user message of the turn in flight. Held by identity (not index) so it
        # survives trimming and mid-turn pruning, and pinned into every window: the
        # model must never lose the statement of what it is doing.
        self.turn_user_msg: dict[str, Any] | None = None
        # First message after the system prompt that the request window includes,
        # held by identity. Chosen when a turn starts and then left alone, so every
        # request in the turn shares one byte-stable prefix (see WINDOW_REFILL).
        # None means "send the whole conversation".
        self.window_anchor: dict[str, Any] | None = None
        # True when the last turn ended without finishing (step limit, cancellation,
        # or an empty answer). `loca -p` turns this into a non-zero exit code.
        self.incomplete = False
        # Sub-agents never print their answer; the main agent does, unless the caller
        # took over the answer channel (one-shot mode writes it to stdout itself).
        self.emit_answer = True
        # What this runner actually did, for the report a cancelled or step-exhausted
        # sub-agent hands back (an empty result taught the parent nothing).
        self.activity: list[str] = []
        self.final_text = ""
        self.steps_used = 0
        # Media loaded by tools mid-step (e.g. read_file on an image), drained into
        # the conversation after the step's tool calls so message order stays valid.
        self.pending_images: list[dict[str, Any]] = []
        self.pending_vision_tier: str | None = None
        self.reset_system(system)

    @property
    def _is_sub(self) -> bool:
        return self.label is not None

    @property
    def _prefix(self) -> str:
        if not self._is_sub:
            return ""
        indent = "  " * max(1, self.depth)
        return f"{indent}[{self.tag}] " if self.tag else indent

    def _emit(self, renderable: Any) -> None:
        """Print, serializing across parallel sub-agents so lines stay intact."""
        if self._is_sub:
            with self.core.io_lock:
                self.core.console.print(renderable)
        else:
            self.core.console.print(renderable)

    def reset_system(self, system: str) -> None:
        self.messages = [{"role": "system", "content": system}]

    def _window_budget(self) -> int:
        """Characters of conversation this tier can take, leaving room to answer.

        Sized off the model's real context window when we know it (85%, so the
        response and the tool schemas fit); otherwise the configured character
        budget."""
        ctx = self.core.models.spec(self.tier).ctx
        if ctx:
            return int(ctx * self.core.chars_per_token(self.tier) * 0.85)
        return max(2000, self.core.config.max_context_chars)

    def _anchor_index(self) -> int:
        """Index of the first message the window includes after the system prompt.

        The anchor is held by identity, not position: compaction and /clear rebuild
        ``messages`` wholesale, and an integer would then point at an unrelated
        message. A vanished anchor means the history was rewritten, so the window
        starts from the beginning of what is left."""
        anchor = self.window_anchor
        if anchor is None:
            return 1
        for i, msg in enumerate(self.messages):
            if msg is anchor:
                return max(1, i)
        self.window_anchor = None
        return 1

    def _window_messages(self, start: int) -> list[dict[str, Any]]:
        """``messages[start:]`` with no tool result orphaned at the front.

        A step's request and its results only make sense together — llama.cpp's
        chat templates reject a window that opens on a result whose call is gone."""
        kept = self.messages[start:]
        while kept and kept[0].get("role") == "tool":
            kept = kept[1:]
        return kept

    def _fit_start(self, target_chars: int, respect_pin: bool = True) -> int:
        """The window start whose messages cost at most ``target_chars``.

        Walks back from the newest message, always keeping at least one however
        large, then makes sure the current turn's user message is inside the result:
        the model must never lose the statement of what it is doing, and a turn that
        outgrows the budget on its own is what pruning and compaction are for."""
        total = 0
        start = len(self.messages)
        for i in range(len(self.messages) - 1, 0, -1):
            cost = _message_chars(self.messages[i])
            if start < len(self.messages) and total + cost > target_chars:
                break
            total += cost
            start = i
        pin = self.turn_user_msg
        if respect_pin and pin is not None:
            for i, msg in enumerate(self.messages):
                if msg is pin:
                    start = min(start, max(1, i))
                    break
        # Extend backwards over results whose owning call would be left outside.
        while start > 1 and self.messages[start].get("role") == "tool":
            start -= 1
        return max(1, start)

    def _reanchor(self, budget: int, respect_pin: bool = True) -> None:
        """Move the window start so the request fits, with headroom to spare.

        Called only when the anchored window genuinely exceeds the budget — at a
        turn boundary, or mid-turn as a last resort. Reclaiming down to
        WINDOW_REFILL of the budget (rather than to the budget) is what keeps the
        prefix stable afterwards: the alternative is re-trimming, and therefore
        re-processing the entire prompt, on every subsequent step."""
        start = self._fit_start(int(budget * WINDOW_REFILL), respect_pin=respect_pin)
        kept = self._window_messages(start)
        self.window_anchor = kept[0] if kept else None

    def start_turn(self) -> None:
        """Choose the request window for the turn that is about to run.

        This is the ONLY place the window normally moves. Trimming per step (the old
        behaviour, which the legacy `context_messages` count cap forced even with a
        mostly-empty context window) changes the prompt prefix on every request and
        throws away llama.cpp's prompt cache: measured on this project, steps that
        should have prefilled ~30 new tokens re-processed 15,000-30,000 instead, at
        20-50 seconds each."""
        budget = self._window_budget() - _message_chars(self.messages[0])
        start = self._anchor_index()
        # A message-count cap is a blunt instrument next to the character budget, so
        # it is off by default; when a user sets one, apply it at the turn boundary
        # rather than on every request.
        keep = self.core.config.context_messages
        if keep and len(self.messages) - 1 > keep:
            start = max(start, len(self.messages) - keep)
        if start != self._anchor_index():
            kept = self._window_messages(start)
            self.window_anchor = kept[0] if kept else None
        if _window_chars(self._current_window()) > budget:
            self._reanchor(budget)

    def _current_window(self) -> list[dict[str, Any]]:
        return self._window_messages(self._anchor_index())

    def _over_budget(self, extra_chars: int) -> bool:
        """Whether the request we are about to send still fits.

        Measured on the WINDOW rather than the whole conversation: messages older
        than the anchor are not being sent, so their bytes are not the problem and
        stubbing them out would free nothing."""
        window = self._current_window()
        overhead = _message_chars(self.messages[0]) + extra_chars
        return _window_chars(window) + overhead > self._window_budget()

    def _ensure_room(self, schema_chars: int) -> None:
        """Make the next request fit, between steps.

        A turn can run 25+ tool calls, each appending a result of up to
        ``max_output_chars``. The oldest tool results IN THE WINDOW are replaced with
        a one-line stub (the model can re-run the tool), then old images, and only
        then does the main agent fall back to full summarizing compaction. Pruning
        edits content in place — ids stay put, so the transcript stays valid — and
        never runs while a response is being generated."""
        if not self._over_budget(schema_chars):
            return

        # Two passes: normally the most recent results are protected, but under real
        # pressure (the system prompt plus tool schemas are already several thousand
        # tokens) protecting four fat results would force a lossy summarizing
        # compaction to reclaim what a stub could. Pruning is recoverable; compaction
        # is not, so it goes last.
        pruned = self._prune_tool_results(schema_chars, protect=PRUNE_KEEP_RECENT_TOOLS)
        if self._over_budget(schema_chars):
            pruned += self._prune_tool_results(schema_chars, protect=1)

        if self._over_budget(schema_chars):
            for msg in self._current_window():
                if msg is self.turn_user_msg or not isinstance(msg.get("content"), list):
                    continue
                if any(
                    isinstance(p, dict) and p.get("type") == "image_url"
                    for p in msg["content"]
                ):
                    msg["content"] = (
                        "[image pruned to save context — read the file again to look at it]"
                    )
                    pruned += 1
                    if not self._over_budget(schema_chars):
                        break

        if pruned:
            self._emit(
                f"[dim]{self._prefix}(pruned {pruned} older tool result(s) "
                "to fit the context window)[/dim]"
            )
        # Sub-agents prune only: compaction rewrites the main conversation, and a
        # sub-agent's history is its own business. A sub-agent that is still over
        # budget drops its oldest messages instead (the anchor moves, once).
        if self._over_budget(schema_chars):
            if self._is_sub:
                self._reanchor(self._window_budget() - _message_chars(self.messages[0]))
            else:
                self.core.compact()

    def _prune_tool_results(self, schema_chars: int, protect: int) -> int:
        """Stub out old tool results, oldest first, keeping the newest ``protect``.

        Only results inside the current window are candidates, and pruning continues
        past the point where the request merely fits (down to WINDOW_REFILL of the
        budget) so the next few steps need no pruning at all — each pruning pass
        rewrites the prompt prefix, and a prefix that changes every step costs a
        full re-prefill every step."""
        window = self._current_window()
        positions = [i for i, m in enumerate(window) if m.get("role") == "tool"]
        if len(positions) <= protect:
            return 0
        budget = self._window_budget() - _message_chars(self.messages[0]) - schema_chars
        target = int(max(0, budget) * WINDOW_REFILL)
        pruned = 0
        for i in positions[:-protect]:
            msg = window[i]
            content = msg.get("content") or ""
            if len(content) < PRUNE_MIN_CHARS or content.startswith(PRUNED_PREFIX):
                continue
            msg["content"] = (
                f"{PRUNED_PREFIX}: {msg.get('name', 'tool')} returned {len(content)} chars. "
                "Run the tool again if you still need this.]"
            )
            pruned += 1
            if _window_chars(self._current_window()) <= target:
                break
        return pruned

    def _window(self) -> list[dict[str, Any]]:
        """The messages to send: the system prompt plus the anchored window.

        The anchor is chosen by ``start_turn`` and then held, so consecutive requests
        in a turn share a byte-identical prefix and the server can reuse its prompt
        cache. It moves here only if the window has genuinely outgrown the budget and
        neither pruning nor compaction reclaimed enough — and then it moves far, not
        by one message, so it does not have to move again next step.

        The current turn's user message is pinned: if the history no longer contains
        it (mid-turn compaction can drop it), it is restated at the front."""
        system = self.messages[0]
        budget = self._window_budget() - _message_chars(system)
        kept = self._current_window()
        if _window_chars(kept) > budget:
            self._reanchor(budget)
            kept = self._current_window()
        if _window_chars(kept) > budget:
            # The turn's own messages outgrew the budget and neither pruning nor
            # compaction could reclaim enough. Dropping history (and restating the
            # task below) is recoverable; sending a request the context window
            # cannot hold is not.
            self._reanchor(budget, respect_pin=False)
            kept = self._current_window()

        pin = self.turn_user_msg
        if pin is not None and not any(m is pin for m in kept):
            kept = [_restated(pin)] + kept
        return [system] + kept

    def run(self, user_input: str) -> str:
        # Register as the current runner for this thread so nested spawns can
        # read our depth (works for sequential and parallel sub-agents alike).
        prev = getattr(self.core._tls, "runner", None)
        self.core._tls.runner = self
        thread = threading.current_thread()
        if self._is_sub:
            with self.core.io_lock:
                self.core._sub_threads.add(thread)
        try:
            return self._run(user_input)
        except KeyboardInterrupt:
            if not self._is_sub:
                raise  # the main turn's interrupt belongs to the REPL
            return self._partial("[cancelled by the user]")
        finally:
            self.core._tls.runner = prev
            if self._is_sub:
                with self.core.io_lock:
                    self.core._sub_threads.discard(thread)

    def _partial(self, label: str) -> str:
        """What a sub-agent reports when it did not finish: the label plus whatever it
        actually managed, so the parent gets facts instead of a bare error."""
        detail = self.final_text or (
            "Tool activity: " + "; ".join(self.activity[-8:]) if self.activity else "no output"
        )
        return f"{label}\n{detail}"

    def _run(self, user_input: str) -> str:
        # A previous turn may have been cut between a tool call and its result
        # (Esc, Ctrl-C, a crash). Patch those holes before adding to the window.
        repair_tool_transcript(self.messages)
        self.turn_user_msg = {"role": "user", "content": user_input}
        self.messages.append(self.turn_user_msg)
        self.incomplete = False
        # Pick the request window ONCE, here, so every request in this turn shares a
        # byte-stable prefix that the server's prompt cache can reuse.
        self.start_turn()
        console = self.core.console
        base = self.core.config.subagent_max_steps if self._is_sub else self.core.config.max_steps
        max_steps = max(1, int(round(base * self.core.step_scale())))
        # Stream only the main agent's output; sub-agent output is dimmed/summarized.
        streaming = self.core.config.stream and not self._is_sub
        render_markdown = (
            self.core.config.render_markdown and not self._is_sub and self.emit_answer
        )
        # Streaming + Markdown used to be mutually exclusive: the answer was buffered
        # and printed at the end, so with the shipped defaults nothing but dimmed
        # reasoning appeared during a 30-second local generation. Now Markdown blocks
        # are rendered as they complete (mdstream), so both work at once.
        md = MarkdownStream(console) if (streaming and render_markdown) else None
        stream_content_live = streaming and not render_markdown and self.emit_answer
        final_text = ""

        show_reasoning = self.core.config.show_reasoning
        # Per-request reasoning control derived from effort (e.g. gpt-oss
        # reasoning_effort low/medium/high) — so effort actually scales thinking.
        spec = self.core.models.spec(self.tier)
        name_hint = Path(spec.gguf).name if spec.gguf else (spec.model or self.core.config.model or "")
        reasoning = reasoning_request(name_hint, self.core.config.effort)

        parts: list[str] = []  # answer segments split by max_tokens truncation
        continuations = 0
        api_recoveries = 0
        empty_nudges = 0
        server_recoveries = 0
        # The tool schemas are part of every request's prompt and are big (they
        # dominate the fixed overhead), so context budgets must include them.
        schemas = self.core.registry.schemas(self.allowed_tools)
        schema_chars = len(json.dumps(schemas))

        # The step budget used to end the turn outright, mid-task, leaving a bare
        # "(stopped)" — a long task needed "continue" typed every 25-38 steps. Now
        # an interactive turn checks in and carries on; only a turn nobody can be
        # asked about (``loca -p``, a sub-agent) stops, and then with a summary.
        budget = max_steps
        steps = 0
        repeat = {"sig": None, "count": 0}
        stop_reason = ""
        while True:
            if self.core.cancel.is_set():
                if self._is_sub:
                    return self._partial("[cancelled by the user]")
                raise KeyboardInterrupt
            if steps >= budget:
                extra = self._step_budget_reached(steps, max_steps)
                if not extra:
                    stop_reason = f"This turn reached its {steps}-step limit"
                    break
                budget = UNLIMITED_STEPS if extra >= UNLIMITED_STEPS else budget + extra
            steps += 1
            if not self._is_sub:
                self._absorb_steering()
            self.steps_used += 1
            self._ensure_room(schema_chars)
            client = self.core.models.client(self.tier)
            # Scale the response cap with effort — thinking counts against it, and
            # effort raises the thinking budget, so the ceiling must rise too.
            token_scale = EFFORT_PROFILES[self.core.config.effort]["token_scale"]
            max_tokens = max(1, int(round(client.max_tokens * token_scale)))
            # "Thinking…" spinner for the main agent, cleared on the first streamed
            # token (or when the call returns tool calls) — makes "thinking" visible
            # and distinct from "doing" (the → tool activity lines). Skipped when
            # the live input area is on screen: the spinner's cursor games would
            # fight the prompt renderer, and the toolbar already shows "working".
            from . import repl as _repl

            spinner = (
                console.status("[dim]✻ Thinking…[/dim]", spinner="dots")
                if not self._is_sub and not _repl.live_input_active()
                else None
            )
            if spinner is not None:
                spinner.start()
            # Feeds the toolbar's live "✻ thinking · 12s" indicator (the Rich spinner
            # above is unreachable while the live input area owns the screen).
            if not self._is_sub:
                _repl.turn_phase("thinking")
            _stopped = {"v": False}

            def _stop_spinner() -> None:
                if spinner is not None and not _stopped["v"]:
                    _stopped["v"] = True
                    spinner.stop()

            # Streamed reasoning is printed without a trailing newline, so anything
            # printed next (a tool line, the answer) used to be glued onto the end of
            # the model's last thinking line.
            open_line = {"v": False}

            def _close_line() -> None:
                if open_line["v"]:
                    open_line["v"] = False
                    console.print()

            def _relabel_spinner() -> None:
                if spinner is not None and not _stopped["v"]:
                    label = _repl.turn_label()
                    spinner.update(f"[dim]✻ {safe(label[:1].upper() + label[1:])}…[/dim]")

            on_text = None
            on_progress = None
            rf: ReasoningFilter | None = None
            if streaming:
                rf = ReasoningFilter()

                def on_text(delta: str, is_reasoning: bool = False, _rf: ReasoningFilter = rf) -> None:
                    if not self._is_sub:
                        _repl.turn_tokens(max(1, len(delta) // 4))
                        phase = "thinking" if is_reasoning else "writing"
                        if _repl.TURN.phase != phase:
                            _repl.turn_phase(phase)
                    if is_reasoning and not self.core.config.show_reasoning:
                        _relabel_spinner()  # hidden thinking: keep the spinner honest
                        return
                    _stop_spinner()  # something is about to print → drop the spinner
                    if is_reasoning:  # the model's thinking, surfaced separately
                        if self.core.config.show_reasoning:
                            # Some templates leave the <think> markers in the reasoning
                            # channel; printing them raw showed a bare "<think>" line.
                            shown = strip_reasoning_tags(delta)
                            if shown:
                                console.print(
                                    shown, end="", style="dim", markup=False, highlight=False
                                )
                                open_line["v"] = not shown.endswith("\n")
                        return
                    for text, is_reason in _rf.feed(delta):  # also split any inline <think>
                        if is_reason:
                            if self.core.config.show_reasoning:
                                console.print(text, end="", style="dim", markup=False, highlight=False)
                                open_line["v"] = not text.endswith("\n")
                        elif md is not None:
                            _close_line()  # thinking above must not run into the answer
                            md.feed(text)
                        elif stream_content_live:
                            console.print(text, end="", markup=False, highlight=False)
                            open_line["v"] = not text.endswith("\n")

                if not self._is_sub:

                    def on_progress(event: dict) -> None:
                        # Prompt reading and tool-call writing stream no text, and
                        # on a long context each can run for minutes.
                        _repl.turn_progress(event)
                        _relabel_spinner()

            window = self._window()
            # Clamp the cap to what actually fits in the model's context window:
            # ctx minus the prompt (~4 chars/token) minus a margin for the system
            # prompt and tool schemas. A response that runs into the end of the
            # window can't be continued or compacted — truncating at the cap and
            # continuing is recoverable; exhausting the context is not.
            ctx = self.core.models.spec(self.tier).ctx
            if ctx:
                cpt = self.core.chars_per_token(self.tier)
                prompt_tokens = int((_window_chars(window) + schema_chars) / cpt)
                room = ctx - prompt_tokens - 1024
                max_tokens = max(1024, min(max_tokens, room))
            try:
                try:
                    message = client.chat(
                        window,
                        tools=schemas,
                        stream=streaming,
                        on_text=on_text,
                        reasoning=reasoning,
                        max_tokens=max_tokens,
                        on_progress=on_progress,
                    )
                finally:
                    _stop_spinner()  # also stops on tool-only responses and on interrupt
            except Exception as exc:
                # The server answered with an error (status code present) — usually
                # llama.cpp failing to parse a tool call whose JSON got truncated by
                # max_tokens. Retrying the same request verbatim won't help (the LLM
                # client already did); feed the error back so the model can adapt.
                # Errors with no status (server unreachable, interrupt) still raise.
                if not isinstance(getattr(exc, "status_code", None), int):
                    # No status code: the server never answered. Usually it died —
                    # OOM-killed llama-servers used to brick their tier for the rest of
                    # the session, with every later request failing on a connection
                    # error the user could not interpret. Restart once and retry the
                    # step (nothing was appended for the failed call, so this is safe).
                    if server_recoveries < MAX_SERVER_RECOVERIES and (
                        self.core.models.handle_connection_error(self.tier, exc)
                    ):
                        server_recoveries += 1
                        self._emit(
                            f"[yellow]{self._prefix}⎿ Model server restarted — retrying "
                            "the request.[/yellow]"
                        )
                        continue
                    raise
                if api_recoveries >= MAX_API_RECOVERIES:
                    raise
                api_recoveries += 1
                err = str(exc)
                if len(err) > 600:
                    err = err[:600] + " …(error truncated)"
                self._emit(
                    f"[yellow]{self._prefix}⎿ Model call failed — feeding the error back "
                    f"so the model can retry ({api_recoveries}/{MAX_API_RECOVERIES}).[/yellow]"
                )
                self.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[Loca] Your previous response was rejected by the model server:\n"
                            f"{err}\n"
                            "This usually means the response was too long and got cut off "
                            "mid-way (for example, one tool call writing a very large file). "
                            "Retry now with a smaller response. If you were writing a long "
                            "file, write it in parts: call write_file with the first portion, "
                            "then call write_file with append=true for each remaining portion."
                        ),
                    }
                )
                continue
            self.core.record_usage(
                window,
                message.content,
                usage=getattr(message, "usage", None),
                tier=self.tier,
                schema_chars=schema_chars,
            )
            # Non-streaming: show the model's thinking (reasoning_content) dimmed.
            if not streaming and not self._is_sub and show_reasoning:
                rc = strip_reasoning_tags(reasoning_content_of(message) or "")
                if rc:
                    console.print(rc, style="dim", markup=False, highlight=False)
            if streaming and rf is not None:
                for text, is_reason in rf.flush():
                    if is_reason and self.core.config.show_reasoning:
                        console.print(text, end="", style="dim", markup=False, highlight=False)
                        open_line["v"] = not text.endswith("\n")
                    elif not is_reason:
                        if md is not None:
                            _close_line()
                            md.feed(text)
                        elif stream_content_live:
                            console.print(text, end="", markup=False, highlight=False)
                            open_line["v"] = not text.endswith("\n")
                if stream_content_live and message.content:
                    console.print()  # newline after the streamed text
                    open_line["v"] = False

            # Keep reasoning out of the stored conversation (saves context).
            clean_content, think_text = strip_reasoning(message.content)
            tool_calls = list(getattr(message, "tool_calls", None) or [])
            # Recover tool calls a local model emitted as text instead of as a
            # structured call (e.g. Qwen3-Coder occasionally drops the <tool_call>
            # wrapper, so the server can't parse it). The server may also parse
            # some calls of a multi-call response and leak the rest into the text,
            # so this runs even when native calls exist (duplicates are dropped).
            if clean_content:
                recovered = recover_tool_calls(clean_content)
                if recovered:
                    merged = merge_tool_calls(tool_calls, recovered)
                    added = len(merged) - len(tool_calls)
                    tool_calls = merged
                    clean_content = strip_tool_call_text(clean_content)
                    if md is not None:
                        md.discard()  # it was protocol markup, not an answer
                    if added:
                        self._emit(
                            f"[dim]{self._prefix}(recovered {added} tool call(s) "
                            "from text output)[/dim]"
                        )
            if not tool_calls:
                # A drifting reasoning model sometimes emits the tool-call markup
                # before closing its thinking block, so the server files it under
                # reasoning — without this scan the calls are lost and the turn
                # ends silently mid-task.
                thinking = "\n".join(
                    t for t in (getattr(message, "reasoning_content", None), think_text) if t
                )
                recovered = recover_tool_calls(thinking) if thinking else []
                if recovered:
                    tool_calls = recovered
                    self._emit(
                        f"[dim]{self._prefix}(recovered {len(recovered)} tool call(s) "
                        "the model emitted inside its thinking)[/dim]"
                    )
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": clean_content}
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ]
            self.messages.append(assistant_msg)

            # A text response that stopped at the max_tokens limit isn't finished —
            # ask the model to pick up where it left off (bounded), and render the
            # stitched answer once at the end instead of a broken fragment now.
            truncated = getattr(message, "finish_reason", None) == "length" and not tool_calls
            if truncated and continuations < MAX_CONTINUATIONS:
                continuations += 1
                # strip_reasoning trimmed outer whitespace; restore what the raw
                # content ended with so the parts join at the true cut point.
                raw = message.content or ""
                parts.append((clean_content or "") + raw[len(raw.rstrip()):])
                self._emit(
                    f"[dim]{self._prefix}(response hit the max_tokens limit — "
                    f"continuing, {continuations}/{MAX_CONTINUATIONS})[/dim]"
                )
                self.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[Loca] Your reply was cut off by the output-token limit. "
                            "Continue from the exact point it stopped — do not repeat "
                            "earlier text, do not restart, no preamble."
                        ),
                    }
                )
                continue
            if parts:
                clean_content = "".join(parts) + (clean_content or "")
                parts = []
            if truncated:
                self._emit(
                    f"[yellow]{self._prefix}⎿ Response still hit the token limit after "
                    f"{MAX_CONTINUATIONS} continuations and may be incomplete — raise "
                    "max_tokens in loca.toml for longer answers.[/yellow]"
                )

            # A response with no text AND no tool call is a dead end: the turn used to
            # just end, leaving the user staring at nothing after a long wait. Nudge
            # once, then say plainly that the model produced nothing.
            if not tool_calls and not clean_content:
                if empty_nudges < MAX_EMPTY_NUDGES:
                    empty_nudges += 1
                    self._emit(
                        f"[dim]{self._prefix}(model returned an empty response — "
                        "nudging it once)[/dim]"
                    )
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[Loca] Your last response was empty — no text and no tool "
                                "call. Answer the request in plain text now, or call a tool."
                            ),
                        }
                    )
                    continue
                thinking = reasoning_content_of(message) or think_text or ""
                self.incomplete = True
                if self._is_sub:
                    # The parent can act on what the worker DID; it cannot act on silence.
                    clean_content = self._partial("[no answer produced]")
                else:
                    clean_content = (
                        "(The model produced no answer"
                        + (f". Its last thinking was:\n{thinking[-500:]}" if thinking else ".)")
                    )

            if clean_content:
                if self._is_sub or not self.emit_answer:
                    if self._is_sub:
                        self._emit(f"[dim]{self._prefix}{safe(clean_content)}[/dim]")
                elif md is not None:
                    _close_line()
                    md.finish()  # renders the last block; the rest already appeared
                elif render_markdown:
                    console.print(Markdown(clean_content))
                elif streaming:
                    pass  # already printed live via on_text
                else:
                    console.print(clean_content, markup=False, highlight=False)
                final_text = clean_content
                self.final_text = clean_content

            if not tool_calls:
                # A message sent while the model was writing its answer arrives
                # with nothing left to do. Carrying on here is what makes "send
                # now" mean now, rather than after the turn that is ending.
                if not self._is_sub and self._absorb_steering():
                    continue
                return final_text

            _close_line()
            for index, tc in enumerate(tool_calls):
                if self.core.cancel.is_set():
                    # Answer the calls we will not run, so the conversation stays
                    # structurally valid for whatever happens next.
                    for pending in tool_calls[index:]:
                        self.messages.append({
                            "role": "tool", "tool_call_id": pending.id,
                            "name": pending.function.name,
                            "content": "[cancelled by the user before this tool ran]",
                        })
                    if self._is_sub:
                        return self._partial("[cancelled by the user]")
                    raise KeyboardInterrupt
                self._run_tool_call(tc)
                count = self._note_repeat(tc, repeat)
                if count >= REPEAT_STOP_AT:
                    stop_reason = (
                        f"You made the same {tc.function.name} call {count} times in a "
                        "row, so the turn was stopped"
                    )
                    break
            self._drain_pending_media()
            if stop_reason:
                break

        self.incomplete = True
        self._emit(
            f"[yellow]{self._prefix}⎿ {safe(stop_reason)} — asking for a progress "
            "summary.[/yellow]"
        )
        summary = self._wrap_up(stop_reason, render_markdown)
        if summary:
            self.final_text = summary
        if self._is_sub:
            # The parent must not read a partial result as a finished one.
            return self._partial(f"[incomplete: {stop_reason.lower()}]")
        return summary or final_text or f"(stopped: {stop_reason.lower()})"

    def _step_budget_reached(self, used: int, chunk: int) -> int:
        """How many more steps the user grants when the budget runs out: ``chunk``,
        UNLIMITED_STEPS, or 0 to stop. Only the main agent asks, and only when
        someone can answer (a terminal, or the browser)."""
        if self._is_sub or not can_ask_user():
            return 0
        from . import repl as _repl

        options = [
            f"Keep going (check in again after {chunk} more steps)",
            "Keep going — don't ask again this turn",
            "Stop and summarize progress",
        ]
        with _repl.suspend_interrupt():
            choice = _repl.select(
                self.core.console,
                f"This turn has used {used} tool-call steps. Keep going?",
                options,
            )
        if choice == 0:
            return chunk
        if choice == 1:
            return UNLIMITED_STEPS
        return 0

    def _note_repeat(self, tc: Any, repeat: dict[str, Any]) -> int:
        """Count consecutive identical tool calls that got identical results; nudge
        the model at the first threshold by appending a note to the result it is
        about to read. The result is part of the match: re-running a command whose
        output changes (a test run after an edit, a build) is progress, not a loop."""
        if tc.function.name in POLLING_TOOLS:
            repeat["sig"], repeat["count"] = None, 0
            return 0
        raw = tc.function.arguments or ""
        try:
            raw = json.dumps(json.loads(raw), sort_keys=True)
        except (TypeError, ValueError):
            pass
        last = self.messages[-1] if self.messages else {}
        result = last.get("content") if last.get("role") == "tool" else None
        sig = (tc.function.name, raw, result if isinstance(result, str) else repr(result))
        repeat["count"] = repeat["count"] + 1 if repeat["sig"] == sig else 1
        repeat["sig"] = sig
        if repeat["count"] == REPEAT_NUDGE_AT and last.get("role") == "tool":
            if isinstance(last.get("content"), str):
                last["content"] += (
                    f"\n\n[Loca] You have now made this exact {tc.function.name} call "
                    f"{REPEAT_NUDGE_AT} times in a row, and it will return the same "
                    "result. Do something different: change the arguments, try another "
                    "approach, or answer with what you have."
                )
        return repeat["count"]

    def _wrap_up(self, reason: str, render_markdown: bool) -> str:
        """One last request, with no tools, for a progress report — so a stopped
        turn ends with what was done and what is left instead of "(stopped)"."""
        self.messages.append({"role": "user", "content": WRAP_UP_PROMPT.format(reason=reason)})
        if not self._is_sub:
            from . import repl as _repl

            _repl.turn_phase("summarizing")
        try:
            client = self.core.models.client(self.tier)
            message = client.chat(self._window(), tools=None, stream=False)
            text, _ = strip_reasoning(message.content)
            text = strip_tool_call_text(text or "").strip()
        except KeyboardInterrupt:
            raise
        except Exception:
            text = ""
        if not text:
            self.messages.pop()  # no report: leave no dangling instruction behind
            return ""
        self.messages.append({"role": "assistant", "content": text})
        if not self._is_sub and self.emit_answer:
            if render_markdown:
                self.core.console.print(Markdown(text))
            else:
                self.core.console.print(text, markup=False, highlight=False)
        return text

    def _absorb_steering(self) -> bool:
        """Add any mid-turn messages to the conversation. True if there were any."""
        notes = self.core.take_steer()
        for note in notes:
            self.messages.append({"role": "user", "content": note})
            self.activity.append(f"steered: {note[:60]}")
            self._emit(f"[cyan]{self._prefix}› {safe(note)}[/cyan]")
        return bool(notes)

    def _run_tool_call(self, tc: Any) -> None:
        """Execute one tool call and ALWAYS append its result message.

        The conversation is only valid if every assistant ``tool_calls`` entry is
        followed by a matching ``role: tool`` message — llama.cpp's chat templates
        reject a window where one is missing, so a raise here would poison every
        later request in the session, not just this step. Nothing in this method may
        propagate an exception (KeyboardInterrupt is deliberately excluded: Esc must
        still unwind the turn, and ``repair_tool_transcript`` patches what it cut)."""
        name = tc.function.name
        result = f"Error: tool '{name}' did not run."
        try:
            args = self._parse_args(tc)
            if isinstance(args, str):  # a message, not arguments
                result = args
            elif self.allowed_tools is not None and name not in self.allowed_tools:
                result = (
                    f"Tool '{name}' is not permitted for this sub-agent "
                    f"(allowed: {', '.join(self.allowed_tools)})."
                )
                self._emit(f"[dim]{self._prefix}✗ {safe(name)} (not permitted)[/dim]")
            else:
                shown = _tool_args(name, args, self.core.workspace)
                self.activity.append(f"{name}({shown})")
                self._emit(f"[dim]{self._prefix}→ {name}({safe(shown)})[/dim]")
                if not self._is_sub:
                    from . import repl as _repl

                    _repl.turn_phase("running", tool=name)
                pre = self.core.hooks.run(
                    "PreToolUse", tool_name=name, payload={"tool": name, "args": args}
                )
                if pre.blocked:
                    result = f"Blocked by a PreToolUse hook: {pre.output or 'no reason given'}"
                else:
                    result = self.core.registry.execute(name, args)
                    post = self.core.hooks.run(
                        "PostToolUse",
                        tool_name=name,
                        payload={"tool": name, "args": args, "result": result[:2000]},
                    )
                    if post.output:
                        result = f"{result}\n\n[PostToolUse hook]\n{post.output}"
                    # Show the OUTCOME, not just the invocation: watching a weak model
                    # work is most of what interrupting it early depends on.
                    self._emit(
                        f"[dim]{self._prefix}  ⎿ "
                        f"{safe(_result_summary(result, self.core.workspace))}[/dim]"
                    )
        except Exception as exc:  # never leave the transcript half-written
            result = f"Error: internal failure running {name}: {type(exc).__name__}: {exc}"
            self._emit(f"[yellow]{self._prefix}⎿ {safe(result)}[/yellow]")
        finally:
            self.messages.append(
                {"role": "tool", "tool_call_id": tc.id, "name": name, "content": result}
            )

    @staticmethod
    def _parse_args(tc: Any) -> dict[str, Any] | str:
        """Arguments for a tool call, or an error message telling the model how to retry.

        Weak models emit JSON that is truncated, or valid JSON of the wrong shape
        (a list, ``null``, a bare string). Tools take keyword arguments, so anything
        but an object is a protocol error the model must be told about."""
        raw = tc.function.arguments or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            snippet = raw if len(raw) <= 300 else raw[:300] + "…(truncated)"
            return (
                f"Error: the arguments for {tc.function.name} were not valid JSON: "
                f"{snippet!r}. Emit the call again with a complete JSON object — if the "
                "arguments were long (e.g. a whole file), split the work into smaller calls."
            )
        if not isinstance(args, dict):
            return (
                f"Error: arguments for {tc.function.name} must be a JSON object of named "
                f"parameters, got {type(args).__name__}. Retry as "
                '{"parameter": "value"}.'
            )
        return args

    def _drain_pending_media(self) -> None:
        """After a step's tool calls, fold in any media a tool loaded (e.g. an image
        read by read_file). Done here — not inside the tool — so all tool results
        for the step are appended first and message ordering stays valid."""
        if self.pending_vision_tier:
            self.tier = self.pending_vision_tier  # subsequent steps run on the vision tier
            self.pending_vision_tier = None
        if self.pending_images:
            parts = self.pending_images
            self.pending_images = []
            self.messages.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "[Image(s) loaded via read_file:]"}, *parts],
                }
            )


class Agent:
    """Interactive session and shared services."""

    def __init__(self, config: Config, console: Console | None = None):
        self.config = config
        self.console = console or Console()
        self.workspace = Path(config.workspace).expanduser().resolve()

        # Skills / commands / named-agents load from a GLOBAL layer (~/.loca/...,
        # applies in every workspace) and a PROJECT layer (workspace-relative);
        # project entries override global ones by name (a global layer under
        # ~/.loca plus a per-project layer). Project memory is handled in memory.py.
        loca_home = Path.home() / ".loca"
        # Built-in skills/agents ship inside the package so they're available in every
        # workspace (not just the Loca repo). They're the lowest-priority layer:
        # a global (~/.loca) or project file with the same name overrides them.
        builtins = Path(__file__).resolve().parent / "builtins"

        def _layers(
            rel: str, global_sub: str, builtin_sub: str | None = None, claude_sub: str | None = None
        ) -> list[Path]:
            project = Path(rel)
            if not project.is_absolute():
                project = self.workspace / project
            layers = [builtins / builtin_sub] if builtin_sub else []
            layers.append(loca_home / global_sub)
            # Claude-compatible project layer (.claude/skills, .claude/commands): Loca
            # follows the same folder layout, so it can run a project authored for Claude
            # with no config. The native .loca layer (project) is added last so it wins.
            if claude_sub:
                layers.append(self.workspace / ".claude" / claude_sub)
            layers.append(project)
            return layers

        self.skills = SkillManager(_layers(config.skills_dir, "skills", "skills", claude_sub="skills"))
        self.commands = CommandManager(_layers(config.commands_dir, "commands", claude_sub="commands"))
        self.agentdefs = AgentDefManager(_layers(config.agents_dir, "agents", "agents"))
        self.hooks = HookManager(config.hooks, self.console, self.workspace, timeout=config.hook_timeout)
        self.background = BackgroundManager(self.workspace)

        self.permissions = PermissionManager(config, self.console, self.workspace)
        self.models = ModelRegistry(config)
        self.llama = LlamaServerManager(config, self.console)
        self.models.server_manager = self.llama  # used for tiers that set `gguf`
        self.router = Router(config, self.models, self.console)
        self.plan_mode = config.plan_mode
        self.todos: list[dict[str, str]] = []  # lightweight task checklist
        self.usage = {"requests": 0, "prompt_chars": 0, "completion_chars": 0}
        # Per-tier chars-per-token, calibrated from server-reported usage.
        self._cpt: dict[str, float] = {}
        # Shared across runners: serializes console/prompt I/O when sub-agents
        # run in parallel, and tracks the current runner per thread (for depth).
        self.io_lock = threading.RLock()
        # Set when the user interrupts: sub-agent runners check it between steps and
        # before each tool call, so Esc stops a fan-out instead of waiting minutes for
        # every worker to finish (the async exception only ever reached the parent).
        self.cancel = threading.Event()
        self._sub_threads: set[threading.Thread] = set()
        # Messages sent while a turn is already running (Ctrl-S in the REPL,
        # Ctrl/Cmd-S in the web UI). The running turn picks them up at its next
        # step, so a turn heading the wrong way can be redirected without being
        # interrupted and restarted.
        self._steer: list[str] = []
        self._tls = threading.local()
        self.permissions.io_lock = self.io_lock

        # Per-turn checkpoints so a bad edit can be taken back (/undo). Kept beside
        # the session snapshots, outside the workspace: a store inside the project
        # would show up in git status and in the agent's own searches.
        from .session import project_dir

        self.checkpoints = CheckpointStore(
            root=project_dir(self.workspace, create=False) / "checkpoints",
            workspace=self.workspace,
            keep=config.checkpoint_keep,
            max_bytes=max(0, config.checkpoint_max_mb) * 1024 * 1024,
            enabled=config.checkpoints,
        )

        ctx = ToolContext(
            config=config,
            console=self.console,
            permissions=self.permissions,
            workspace=self.workspace,
            skills=self.skills,
            checkpoints=self.checkpoints,
        )
        self.registry = build_registry(ctx)
        ctx.core = self  # let spawn_agent / set_model reach back into the session

        # Connect external MCP servers and fold their tools into the registry.
        self.mcp = MCPManager(config.mcp_servers, self.console)
        for tool in self.mcp.start_all():
            self.registry.add(tool)

        self.main = AgentRunner(self, tier=self.models.default_tier(), system=self._system())

    # -- prompts / session management -----------------------------------
    def _system(self) -> str:
        return build_system_prompt(
            self.config, self.skills, self.workspace, self.models, self.plan_mode, self.agentdefs
        )

    def refresh_system(self) -> None:
        """Rewrite the live system prompt to reflect current plan/effort/etc."""
        self.main.messages[0] = {"role": "system", "content": self._system()}

    def steer(self, text: str) -> bool:
        """Hand a message to the turn that is already running.

        Queuing waits for the turn to end; this does not. The message is added to
        the conversation at the next step boundary, so the model sees it before
        deciding what to do next."""
        text = (text or "").strip()
        if not text:
            return False
        with self.io_lock:
            self._steer.append(text)
        return True

    def take_steer(self) -> list[str]:
        """Drain the messages sent mid-turn, if any."""
        with self.io_lock:
            pending, self._steer = self._steer, []
        return pending

    def request_cancel(self) -> None:
        """Stop every runner as soon as it reaches a safe point, and nudge the
        sub-agent threads so a blocked one unwinds too."""
        self.cancel.set()
        import ctypes

        with self.io_lock:
            threads = list(self._sub_threads)
        for thread in threads:
            if thread.ident is not None and thread.is_alive():
                ctypes.pythonapi.PyThreadState_SetAsyncExc(
                    ctypes.c_long(thread.ident), ctypes.py_object(KeyboardInterrupt)
                )

    def step_scale(self) -> float:
        return EFFORT_PROFILES[self.config.effort]["step_scale"]

    # -- usage / context meter ------------------------------------------
    def chars_per_token(self, tier: str | None = None) -> float:
        """Characters per token for a tier — the conversion every budget depends on.

        Starts at the usual English-prose ratio and is re-calibrated from the token
        counts the server reports (``record_usage``), because code and diffs run far
        denser than prose: assuming 4.0 for a Python file under-counts by 20-35%, and
        an under-counted window is one that overflows the model's real context."""
        return self._cpt.get(tier or self.main.tier, DEFAULT_CHARS_PER_TOKEN)

    def record_usage(
        self,
        window: list[dict[str, Any]],
        completion: str | None,
        usage: Any = None,
        tier: str | None = None,
        schema_chars: int = 0,
    ) -> None:
        prompt_chars = _window_chars(window)
        self.usage["requests"] += 1
        self.usage["prompt_chars"] += prompt_chars
        self.usage["completion_chars"] += len(completion or "")
        # Calibrate chars-per-token from what the server actually counted, smoothed so
        # one odd request can't swing the budget. Includes the tool schemas, which are
        # part of the prompt the server tokenized.
        tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
        if tokens and tier:
            observed = (prompt_chars + schema_chars) / tokens
            observed = min(6.0, max(2.0, observed))
            previous = self._cpt.get(tier, DEFAULT_CHARS_PER_TOKEN)
            self._cpt[tier] = 0.7 * previous + 0.3 * observed

    def context_report(self) -> str:
        ctx = self.context_chars()
        budget = max(1, self.config.max_context_chars)
        pct = 100 * ctx / budget
        total_tok = (self.usage["prompt_chars"] + self.usage["completion_chars"]) // 4
        return (
            f"Context window: {ctx:,}/{budget:,} chars (~{ctx // 4:,} tokens, {pct:.0f}% of budget)\n"
            f"This session: {self.usage['requests']} model requests, "
            f"~{total_tok:,} tokens processed (estimated; local models are free)"
        )

    def status_line(self) -> str:
        pct = 100 * self.context_chars() / max(1, self.config.max_context_chars)
        return f"context {pct:.0f}% · effort {self.config.effort}"

    def set_plan_mode(self, on: bool) -> None:
        self.plan_mode = on
        self.permissions.plan_mode = on
        self.refresh_system()

    def set_effort(self, level: str) -> None:
        from .config import VALID_EFFORT

        if level not in VALID_EFFORT:
            raise ValueError(f"effort must be one of {VALID_EFFORT}")
        self.config.effort = level
        self.refresh_system()

    def preload_local_models(self) -> list[str]:
        """Start managed llama-servers at startup instead of on first use.

        Spawns are non-blocking: each model loads in the background while the
        user types; the first request that needs a tier just waits out whatever
        loading remains. Returns the tiers whose servers were started.

        The default tier always preloads. Further gguf tiers (the small/router
        tier also serves auto-routing, low-effort turns, and compaction
        summaries) preload only while everything started so far still fits the
        GPU's share of memory TOGETHER — each tier's context was auto-sized
        assuming it had the machine to itself, so co-loading two big models on
        a smaller machine would thrash. Tiers that don't fit keep loading
        lazily on first use. The vision tier stays lazy too: it's only needed
        when a turn carries an image.
        """
        from .hardware import gpu_budget_bytes

        candidates = [self.models.default_tier(), self.config.router_tier]
        candidates += [t for t in self.models.tiers() if t != self.config.vision_tier]
        budget = gpu_budget_bytes()
        started: list[str] = []
        seen: set[str] = set()
        used = 0
        for tier in candidates:
            if not tier or tier in seen or not self.models.has_tier(tier):
                continue
            seen.add(tier)
            spec = self.models.spec(tier)
            if not spec.gguf:
                continue
            gguf = Path(spec.gguf).expanduser()
            if not gguf.is_file():
                continue
            # Priced by the arbiter's own estimator (real GGUF geometry), so the
            # startup decision and the later eviction decisions agree. It used
            # to use a flat per-token heuristic that priced Qwen3.6 ~7x too high.
            cost = self.llama.estimate_bytes(spec)
            if started and used + cost > budget:
                continue  # doesn't fit alongside what's already loading
            try:
                self.llama.start(tier, spec)
            except Exception as exc:
                self.console.print(
                    f"[yellow]Could not preload tier '{tier}': {safe(exc)}[/yellow]"
                )
                continue
            started.append(tier)
            used += cost
        return started

    def use_local_model(self, lm, tier: str | None = None) -> str:
        """Point a tier at a discovered local .gguf and start loading it now.

        Updates the tier's gguf path and sampling profile, stops any managed
        llama-server already running for it, drops the cached client, and
        spawns a fresh server for the new model right away (loading proceeds
        in the background; the next request waits for it).
        """
        tier = tier or self.models.default_tier()
        spec = self.models.spec(tier)
        spec.gguf = str(lm.path)
        spec.model = ""  # let the server report the model id
        prof = lm.profile()
        spec.temperature = prof.get("temperature")
        spec.top_p = prof.get("top_p")
        spec.top_k = prof.get("top_k")
        spec.min_p = prof.get("min_p")
        spec.repeat_penalty = prof.get("repeat_penalty")
        if not spec.ctx:
            spec.ctx = 32768
        self.llama.stop(tier)
        self.models._clients.pop(tier, None)
        try:
            self.llama.start(tier, spec)
        except Exception:
            pass  # surfaced with a friendly error on first use
        self.main.tier = tier
        return tier

    def reload_models(self) -> None:
        """Re-read config from disk (e.g. after /init wrote one) and rebuild the
        model registry + tiers in place, so the running session picks up new models."""
        from .config import load_config

        cfg = load_config()
        for field in ("models", "default_tier", "router_tier", "routing_mode",
                      "max_context_chars", "models_dir"):
            setattr(self.config, field, getattr(cfg, field))
        self.models = ModelRegistry(self.config)
        self.models.server_manager = self.llama
        self.router.registry = self.models
        self.main.tier = self.models.default_tier()
        self.refresh_system()

    @property
    def messages(self) -> list[dict[str, Any]]:
        return self.main.messages

    def clear(self) -> None:
        """Forget the conversation but keep the (refreshed) system prompt."""
        self.skills.reload()
        self.commands.reload()
        self.agentdefs.reload()
        self.todos = []
        # Forget which files were read: after /clear the model has no memory of their
        # contents, so the read-before-edit guard must not still vouch for them.
        self.registry.ctx.seen_files.clear()
        self.main.tier = self.models.default_tier()
        self.main.turn_user_msg = None
        self.main.reset_system(self._system())

    # -- context compaction ---------------------------------------------
    def context_chars(self) -> int:
        return _window_chars(self.main.messages)

    def maybe_compact(self) -> None:
        if self.context_chars() > self.config.max_context_chars:
            self.compact()

    def compact(self) -> str:
        """Summarize older turns into a single note, preserving recent ones."""
        repair_tool_transcript(self.main.messages)  # never split a call from its result
        msgs = self.main.messages
        keep = max(0, self.config.compact_keep_recent)
        if len(msgs) <= keep + 1:
            return "Nothing to compact yet."
        system = msgs[0]
        head = msgs[1:-keep] if keep else msgs[1:]
        tail = msgs[-keep:] if keep else []
        if not head:
            return "Nothing to compact yet."
        # Don't leave an orphaned tool result at the start of the kept tail.
        while tail and tail[0].get("role") == "tool":
            tail = tail[1:]

        # Summarizing means a full model call on a local machine: seconds to minutes.
        # Say so before it starts, not after.
        self.console.print(f"[dim](compacting {len(head)} earlier messages…)[/dim]")
        summary = self._summarize(_render_transcript(head))
        if summary is None:
            # The conversation is the user's work. A failed summary is a reason to
            # keep everything, not to replace it with an apology — there is no undo.
            self.console.print(
                "[yellow]Compaction failed (the summarizing model did not answer) — "
                "keeping the full history. Free context with /clear if needed.[/yellow]"
            )
            return "Compaction failed; history unchanged."

        note = {"role": "user", "content": self._summary_note(head, summary)}
        self.main.messages = [system, note] + tail
        self.console.print(f"[dim](compacted {len(head)} earlier messages into a summary)[/dim]")
        return f"Compacted {len(head)} messages into a summary."

    def _summary_note(self, head: list[dict[str, Any]], summary: str) -> str:
        """The replacement message: the goal verbatim, live todos, then the summary.

        The original request and the checklist are carried over in Python rather than
        trusted to a small model's summary — they are the two things whose loss
        derails the rest of the session."""
        parts = [
            "[Conversation summary — the earlier turns were compacted to save context. "
            "This note replaces them; treat it as ground truth.]"
        ]
        first_user = next(
            (
                _content_text(m.get("content"))
                for m in head
                if m.get("role") == "user" and _content_text(m.get("content")).strip()
            ),
            "",
        )
        if first_user:
            parts.append(f'Original request (verbatim):\n"{first_user[:600]}"')
        if self.todos:
            marks = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
            rendered = "\n".join(
                f"{marks.get(t.get('status'), '[ ]')} {t.get('content', '')}" for t in self.todos
            )
            parts.append(f"Task checklist (still current):\n{rendered}")
        parts.append(summary)
        return "\n\n".join(parts)

    def _summary_tier(self) -> str:
        """Which model summarizes: one that is already loaded, if there is one.

        The cheap tier looks attractive but on a memory-bound machine it is usually
        NOT resident — summarizing there cold-loads a second llama-server beside the
        big one, which stalls the compaction for minutes and can overcommit RAM."""
        cheap = self.models.cheapest() if len(self.models.tiers()) > 1 else None
        for tier in (cheap, self.main.tier):
            if not tier or not self.models.has_tier(tier):
                continue
            spec = self.models.spec(tier)
            if not spec.gguf:
                return tier  # a remote endpoint costs nothing to reach
            server = getattr(self.llama, "_servers", {}).get(tier)
            if server is not None and server.ready.is_set():
                return tier
        return self.main.tier

    def _summarize(self, transcript: str) -> str | None:
        """A structured summary of `transcript`, or None if the model didn't produce one."""
        cap = max(2000, self.config.max_context_chars)
        if len(transcript) > cap:
            # Elide the MIDDLE. Head-truncating threw away the most recent turns —
            # exactly the context compaction exists to carry forward.
            head_cap = cap // 4
            transcript = (
                transcript[:head_cap]
                + "\n\n...[middle of the conversation elided]...\n\n"
                + transcript[-(cap - head_cap):]
            )
        try:
            msg = self.models.client(self._summary_tier()).chat(
                [
                    {"role": "system", "content": SUMMARY_PROMPT},
                    {"role": "user", "content": transcript},
                ],
                max_tokens=2048,  # a thinking model must not spend the whole budget here
            )
            clean, _ = strip_reasoning(msg.content)
            return clean or None
        except Exception as exc:
            self.console.print(f"[dim](summarizer error: {safe(exc)})[/dim]")
            return None

    # -- turns -----------------------------------------------------------
    def run_turn(self, user_input: str | list) -> str:
        self.cancel.clear()  # a cancellation belongs to the turn it interrupted
        self.maybe_compact()
        text = _content_text(user_input)
        # Open a checkpoint for this turn. Nothing is written unless a file tool
        # changes something, and an interrupted turn still closes below — that is
        # exactly when the user is most likely to want /undo.
        self.checkpoints.begin(text)
        submit = self.hooks.run("UserPromptSubmit", payload={"prompt": text})
        if submit.output:
            note = f"\n\n[context from UserPromptSubmit hook]\n{submit.output}"
            if isinstance(user_input, list):
                user_input = [*user_input, {"type": "text", "text": note}]
            else:
                user_input = f"{user_input}{note}"
        # A turn with an image goes to the vision tier (if configured); otherwise route by task.
        if _has_image(user_input) and self.config.vision_tier and self.models.has_tier(self.config.vision_tier):
            tier = self.config.vision_tier
            self.main.tier = tier
            self.console.print(f"[dim](image → vision tier '{tier}')[/dim]")
        else:
            tier = self.router.choose_tier(text)
            self.main.tier = tier
            if self.config.routing_mode == "auto" and len(self.models.tiers()) > 1:
                self.console.print(f"[dim](routing → {tier})[/dim]")
        try:
            result = self.main.run(user_input)
        finally:
            saved = self.checkpoints.finish()
            if saved is not None:
                self.console.print(
                    f"[dim](checkpointed {len(saved.paths())} file(s) — /undo reverts "
                    "this turn)[/dim]"
                )
        stop = self.hooks.run("Stop", payload={"final": result[:2000]})
        if stop.output:
            self.console.print(f"[dim][Stop hook] {safe(stop.output)}[/dim]")
        return result

    def undo(self, turn: int | None = None) -> str:
        """Put back the files a turn changed (and every turn after it).

        The conversation is deliberately left alone — the model needs to know what it
        did — but it is told the changes are gone, so it does not keep building on
        edits that no longer exist.
        """
        if not self.config.checkpoints:
            return "Checkpoints are turned off (`checkpoints = false`), so there is nothing to undo."
        saved = self.checkpoints.all()
        if not saved:
            return (
                "Nothing to undo: no turn in this session has changed a file yet. "
                "(Files written by a shell command are not tracked.)"
            )
        if turn is not None and not any(cp.turn == turn for cp in saved):
            available = ", ".join(str(cp.turn) for cp in saved)
            return f"No checkpoint for turn {turn}. Available: {available}."
        target = next(cp for cp in saved if turn is None or cp.turn == turn) if turn else saved[-1]
        undoing = [cp for cp in saved if cp.turn >= target.turn]
        restored, problems = self.checkpoints.restore_to(target.turn)

        # The files are back; make sure the model knows, or it will keep editing
        # against a version that no longer exists.
        if restored:
            self.main.messages.append({
                "role": "user",
                "content": (
                    "[Loca] The user ran /undo: the file changes from "
                    + (
                        "your previous turn" if len(undoing) == 1
                        else f"your previous {len(undoing)} turns"
                    )
                    + " have been reverted on disk. Those files are back to their "
                    "earlier contents — do not assume your edits are present. Read a "
                    "file again before editing it."
                ),
            })
            # Those files must be re-read before they can be edited again.
            for path in restored:
                self.registry.ctx.forget_seen(Path(path.rstrip("/")))

        lines = [
            f"Undid {len(undoing)} turn(s), restoring {len(restored)} path(s):"
        ] + [f"  {_rel(p, self.workspace)}" for p in restored[:20]]
        if len(restored) > 20:
            lines.append(f"  … and {len(restored) - 20} more")
        if problems:
            lines.append("Could not restore:")
            lines.extend(f"  {p}" for p in problems)
        # Plain text on purpose: the caller prints this with markup disabled, so
        # style tags here would show up literally, escaped, in the transcript.
        lines.append("Note: files changed by shell commands are not checkpointed.")
        return "\n".join(lines)

    def checkpoint_report(self) -> str:
        """What /undo would revert, newest last."""
        saved = self.checkpoints.all()
        if not saved:
            return "No checkpoints yet in this session (no turn has changed a file)."
        lines = ["[bold]Checkpoints[/bold] [dim](newest last; /undo <turn> rewinds to before it)[/dim]"]
        for cp in saved:
            lines.append(f"  {safe(cp.describe())}")
            for path in cp.paths()[:6]:
                lines.append(f"      {safe(_rel(path, self.workspace))}")
            if len(cp.paths()) > 6:
                lines.append(f"      … and {len(cp.paths()) - 6} more")
            for skipped in cp.skipped:
                lines.append(f"      [yellow]{safe(skipped)} (not snapshotted)[/yellow]")
        return "\n".join(lines)

    def run_skill(self, name: str, arg: str) -> str:
        """Invoke a skill by name (the /<skill-name> path): load its full instructions
        inline, substitute $ARGUMENTS / $1..$9 with the given args, and run a turn that
        follows them. This is the explicit counterpart to the model deciding to pull a
        skill in itself via the load_skill tool (intelligent invocation)."""
        import shlex

        skill = self.skills.get(name)
        if skill is None:
            self.console.print(f"[red]No skill named '{safe(name)}'.[/red]")
            return ""
        body = skill.body.replace("$ARGUMENTS", arg)
        try:
            parts = shlex.split(arg)
        except ValueError:
            parts = arg.split()
        for i in range(1, 10):
            body = body.replace(f"${i}", parts[i - 1] if i <= len(parts) else "")
        prompt = (
            f"Use the '{skill.name}' skill (invoked via /{skill.name}).\n"
            f"Skill directory: {skill.dir}\n"
            f"Arguments: {arg or '(none)'}\n\n"
            f"Follow these instructions:\n\n{body}"
        )
        return self.run_turn(prompt)

    # -- sub-agents ------------------------------------------------------
    def current_depth(self) -> int:
        """Nesting depth of the runner executing on this thread (0 = main)."""
        runner = getattr(self._tls, "runner", None)
        return runner.depth if runner is not None else 0

    def note_image(self, part: dict[str, Any], vision_tier: str | None = None) -> None:
        """Queue an image (an OpenAI image_url part) loaded by a tool onto the
        runner executing on this thread; the runner folds it into the conversation
        after the current step. ``vision_tier`` requests a switch to a vision model."""
        runner = getattr(self._tls, "runner", None)
        if runner is None:
            return
        runner.pending_images.append(part)
        if vision_tier:
            runner.pending_vision_tier = vision_tier

    def note_seen_paths(self, attachments: list[Any]) -> None:
        """Mark @mentioned files as 'read' for the read-before-edit guard.

        Accepts plain path strings or :class:`mentions.Attachment` tuples; an
        attachment that was truncated counts as partly read, so the model can edit
        precise strings in it but cannot overwrite the whole file from a partial view.
        """
        ctx = self.registry.ctx
        for item in attachments:
            token = getattr(item, "token", item)
            partial = bool(getattr(item, "partial", False))
            p = Path(token).expanduser()
            if not p.is_absolute():
                p = self.workspace / token
            ctx.mark_seen(p, full=not partial)

    def run_subagent(
        self, task: str, tier: str | None = None, context: str | None = None, agent: str | None = None
    ) -> str:
        """Run one sub-agent synchronously."""
        depth = self.current_depth() + 1
        if depth > self.config.max_subagent_depth:
            return (
                "Error: maximum sub-agent nesting depth reached. "
                "Complete this subtask directly instead of spawning another agent."
            )
        return self._run_one(task, tier, context, depth, tag=None, agent=agent)

    def run_subagents(self, tasks: list[dict[str, Any]]) -> str:
        """Run several sub-agents concurrently and return their combined results."""
        if not tasks:
            return "Error: 'tasks' must be a non-empty list."
        depth = self.current_depth() + 1
        if depth > self.config.max_subagent_depth:
            return (
                "Error: maximum sub-agent nesting depth reached. "
                "Complete these subtasks directly instead of spawning more agents."
            )
        if len(tasks) == 1:
            spec = tasks[0]
            return self._run_one(
                spec.get("task", ""), spec.get("tier") or None, spec.get("context"),
                depth, tag="A1", agent=spec.get("agent"),
            )

        # Resolve + pre-warm a client per distinct tier so lazy creation doesn't
        # race across worker threads.
        for spec in tasks:
            t = spec.get("tier") or self.router.choose_tier(spec.get("task", ""))
            if not self.models.has_tier(t):
                t = self.models.default_tier()
            self.models.client(t)

        n = len(tasks)
        workers = min(n, max(1, self.config.max_parallel_agents))
        with self.io_lock:
            self.console.print(
                f"[magenta]{'  ' * (depth - 1)}∟ spawning {n} parallel sub-agents "
                f"(up to {workers} at once)[/magenta]"
            )

        results: list[str] = [""] * n

        def work(index: int, spec: dict[str, Any]) -> tuple[int, str]:
            res = self._run_one(
                spec.get("task", ""),
                spec.get("tier") or None,
                spec.get("context"),
                depth,
                tag=f"A{index + 1}",
                agent=spec.get("agent"),
            )
            return index, res

        # Explicit pool rather than `with`: the context manager joins every worker on
        # exit, so an interrupt had to wait out the slowest sub-agent — minutes on a
        # local model, and after exit killed the servers the workers ground through
        # connection-refused retries (the Ctrl-C hang).
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        futures = [pool.submit(work, i, spec) for i, spec in enumerate(tasks)]
        try:
            concurrent.futures.wait(futures)
        except KeyboardInterrupt:
            self.request_cancel()
            concurrent.futures.wait(futures, timeout=8)
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        for i, fut in enumerate(futures):
            if not fut.done():
                results[i] = "[cancelled before this sub-agent finished]"
                continue
            try:
                _, res = fut.result()
                results[i] = res
            except concurrent.futures.CancelledError:
                results[i] = "[cancelled before this sub-agent started]"
            except Exception as exc:
                # One sub-agent failing used to raise out of the collection loop and
                # throw away every other agent's completed work.
                results[i] = f"[error] this sub-agent failed: {type(exc).__name__}: {exc}"

        blocks = []
        for i, spec in enumerate(tasks):
            title = spec.get("task", "")[:80]
            blocks.append(f"=== Sub-agent A{i + 1} (task: {title}) ===\n{results[i]}")
        return "\n\n".join(blocks)

    def _run_one(
        self, task: str, tier: str | None, context: str | None, depth: int,
        tag: str | None, agent: str | None = None,
    ) -> str:
        adef = self.agentdefs.get(agent) if agent else None
        if agent and adef is None:
            return f"Error: no named agent '{agent}'. Available: {', '.join(d.name for d in self.agentdefs.all()) or '(none)'}"

        allowed = adef.tools if adef is not None else None
        if adef is not None and adef.tools:
            # A `tools:` list naming only tools that don't exist leaves the sub-agent
            # with NO tools, and it then answers from imagination with no way to gather
            # a single fact. Say so instead.
            unknown = adef.unknown_tools(set(self.registry.names()))
            if unknown and len(unknown) == len(adef.tools):
                return (
                    f"Error: agent '{adef.name}' whitelists only unknown tools "
                    f"({', '.join(unknown)}), so it would run with no tools at all. "
                    "Fix its 'tools:' frontmatter."
                )
            if unknown:
                allowed = [t for t in adef.tools if t not in unknown]
                with self.io_lock:
                    self.console.print(
                        f"[yellow](agent '{safe(adef.name)}': ignoring unknown tools: "
                        f"{safe(', '.join(unknown))})[/yellow]"
                    )

        chosen = tier or (adef.tier if adef and adef.tier else None) or self.router.choose_tier(task)
        if not self.models.has_tier(chosen):
            chosen = self.models.default_tier()
        # Sub-agents get the project/user memory too: standing rules ("always work on a
        # branch") and project conventions applied to the main agent but not to the
        # worker actually making the edits.
        memory = _load_memory_for_subagent(self.config, self.workspace)
        if adef is not None:
            system = build_named_subagent_prompt(
                adef, self.skills, self.workspace, chosen, memory=memory
            )
        else:
            system = build_subagent_prompt(
                self.config, self.skills, self.workspace, chosen, memory=memory
            )

        indent = "  " * (depth - 1)
        who = f" {tag}" if tag else ""
        who += f" '{agent}'" if agent else ""
        with self.io_lock:
            self.console.print(
                f"[magenta]{indent}∟ sub-agent{safe(who)} (tier: {chosen}):[/magenta] "
                f"{safe(task[:100])}"
            )
        runner = AgentRunner(
            self,
            tier=chosen,
            system=system,
            label=f"sub:{chosen}",
            depth=depth,
            tag=tag,
            allowed_tools=allowed,
        )
        prompt = task
        if context:
            prompt = f"Context from the main agent:\n{context}\n\nYour task:\n{task}"
        started = time.monotonic()
        result = runner.run(prompt)
        elapsed = time.monotonic() - started
        with self.io_lock:
            self.console.print(
                f"[magenta]{indent}∟ sub-agent{safe(who)} done[/magenta] "
                f"[dim]({runner.steps_used} steps, {elapsed:.0f}s)[/dim]"
            )
        if not result.strip():
            result = runner._partial("[no report produced]")
        # Bound what a sub-agent can inject into the parent's context: an unbounded
        # report can consume the window the parent needs to act on it.
        return self.registry.ctx.truncate(result, self.config.subagent_result_chars)


INTERRUPTED_RESULT = (
    "[interrupted — this tool call was cancelled before a result was recorded. It may or "
    "may not have taken effect; check before relying on it, and re-run if needed.]"
)


def repair_tool_transcript(messages: list[dict[str, Any]]) -> int:
    """Give every assistant ``tool_calls`` entry a matching tool result.

    A turn can end between "assistant asked for a tool" and "tool answered" — Esc,
    Ctrl-C, a crashed renderer, a killed server. The dangling call makes the whole
    window unusable (llama.cpp's templates raise on it), so the next turn would fail
    for a reason that looks nothing like the cause. Runs before each turn and before
    compaction; returns how many placeholders it inserted.
    """
    repaired = 0
    i = 0
    while i < len(messages):
        msg = messages[i]
        calls = msg.get("tool_calls") if msg.get("role") == "assistant" else None
        if not calls:
            i += 1
            continue
        j = i + 1
        answered: set[str] = set()
        while j < len(messages) and messages[j].get("role") == "tool":
            answered.add(messages[j].get("tool_call_id"))
            j += 1
        missing = [tc for tc in calls if tc.get("id") not in answered]
        for offset, tc in enumerate(missing):
            messages.insert(
                j + offset,
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "name": tc.get("function", {}).get("name", "unknown"),
                    "content": INTERRUPTED_RESULT,
                },
            )
        repaired += len(missing)
        i = j + len(missing)
    return repaired


def _load_memory_for_subagent(config: Config, workspace: Path) -> str:
    from .memory import load_memory

    try:
        return load_memory(workspace, config.memory_file)
    except Exception:
        return ""  # memory is a convenience; never fail a spawn over it


def _content_text(content: Any) -> str:
    """Extract the text from a message's content (string or multimodal list)."""
    if isinstance(content, list):
        return " ".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return content or ""


def _message_chars(message: dict[str, Any]) -> int:
    """Prompt characters one message costs: text, tool-call args, and image data.

    Image parts matter: a base64 data URL is hundreds of thousands of characters, so
    counting only the text made an image-carrying conversation look nearly empty —
    compaction never fired and the context meter under-reported."""
    total = len(_content_text(message.get("content")))
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                total += len(url)
    for tc in message.get("tool_calls") or []:
        total += len(tc.get("function", {}).get("arguments", "") or "")
    return total


def _window_chars(messages: list[dict[str, Any]]) -> int:
    """Total prompt characters in a message window."""
    return sum(_message_chars(m) for m in messages)


def _restated(pin: dict[str, Any]) -> dict[str, Any]:
    """The pinned user message, marked as a restatement when it is out of position."""
    content = pin.get("content")
    if isinstance(content, str):
        return {
            "role": "user",
            "content": (
                "[Your current task, restated — earlier context was trimmed to fit the "
                "context window:]\n" + content
            ),
        }
    return dict(pin)


def _has_image(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in content
    )


def _render_transcript(messages: list[dict[str, Any]]) -> str:
    """Flatten messages into a plain-text transcript for summarization."""
    lines = []
    for m in messages:
        role = m.get("role", "?")
        content = _content_text(m.get("content")).strip()
        if role == "assistant" and m.get("tool_calls"):
            names = ", ".join(tc["function"]["name"] for tc in m["tool_calls"])
            lines.append(f"assistant: {content} [called: {names}]")
        elif role == "tool":
            lines.append(f"tool[{m.get('name', '?')}]: {content[:500]}")
        else:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _rel(path: str, workspace: Path | None) -> str:
    """A workspace-relative path for display.

    Models write absolute paths, and in a deep directory that is 100 characters of
    prefix on every line of the transcript before anything informative appears."""
    if not workspace or not path:
        return path
    try:
        candidate = Path(path)
        if candidate.is_absolute():
            return str(candidate.relative_to(workspace)) or "."
    except (ValueError, OSError):
        pass
    return path


def _tool_args(name: str, args: dict[str, Any], workspace: Path | None = None) -> str:
    """One-line argument display, per tool.

    The generic key=value dump buried the one thing that matters (which file? which
    command?) behind whatever the model happened to send first."""
    def take(*keys: str) -> str | None:
        for key in keys:
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    def show_path(*keys: str) -> str | None:
        found = take(*keys)
        return _rel(found, workspace) if found else None

    if name in ("read_file", "read_notebook"):
        path = show_path("path")
        span = ""
        if args.get("start_line"):
            span = f":{args['start_line']}" + (f"-{args['end_line']}" if args.get("end_line") else "")
        return f"{path}{span}" if path else _brief_args(args)
    if name in ("write_file", "edit_file", "edit_notebook", "make_dir", "delete_path"):
        path = show_path("path")
        if path is None:
            return _brief_args(args)
        extra = ""
        if name == "write_file":
            extra = f" (+{len(args.get('content') or '')} chars)"
            if args.get("append"):
                extra += " append"
        return f"{path}{extra}"
    if name == "move_path":
        return f"{show_path('src')} → {show_path('dst')}"
    if name in ("run_shell", "run_background"):
        from .tools.shell import normalize_cd

        raw = take("command") or ""
        # Show what will actually run: the tool strips a `cd <dir> &&` prefix into a
        # working directory, and the display used to spend its whole 100-character
        # budget on that path while the command itself was cut off.
        command, cwd = normalize_cd(raw, workspace or Path("."))
        command = command.replace("\n", " ↵ ")
        shown = command[:100] + ("…" if len(command) > 100 else "")
        where = _rel(cwd, workspace) if cwd else _rel(take("cwd") or "", workspace)
        return f"{shown}  [in {where}]" if where and where != "." else shown
    if name in ("grep", "glob"):
        pattern = take("pattern") or ""
        where = show_path("path") or take("glob")
        return f"{pattern!r}" + (f" in {where}" if where else "")
    if name in ("web_search", "web_fetch", "browser_fetch", "deep_research"):
        return take("query", "url", "topic") or _brief_args(args)
    if name in ("spawn_agent", "spawn_agents"):
        if name == "spawn_agents":
            tasks = args.get("tasks") or []
            return f"{len(tasks)} task(s)" if isinstance(tasks, list) else _brief_args(args)
        agent_name = take("agent")
        task = (take("task") or "")[:70]
        return f"{agent_name}: {task}" if agent_name else task
    return _brief_args(args)


def _result_summary(result: str, workspace: Path | None = None) -> str:
    """A one-line summary of a tool result, for the ⎿ line under the call.

    Workspace paths are shortened for display only — the model still receives the
    absolute path in the result itself, which is what keeps it unambiguous."""
    text = (result or "").strip()
    if workspace:
        text = text.replace(str(workspace) + "/", "").replace(str(workspace), ".")
    if not text:
        return "(no output)"
    lines = text.splitlines()
    if text.startswith("Error") or text.startswith("Blocked") or text.startswith("Denied"):
        return lines[0][:160]
    # run_shell results start with "$ cmd" then "(exit code: N)" (see tools/shell.py).
    exit_code = None
    for line in lines[:3]:
        if line.startswith("(exit code:"):
            exit_code = line[len("(exit code:"):].strip(" )")
            break
    if exit_code is not None:
        body = [ln for ln in lines if ln and not ln.startswith(("$ ", "(exit code:", "--- std"))]
        head = body[0][:100] if body else "(no output)"
        return f"exit {exit_code} · {len(body)} line(s) · {head}"
    if len(lines) == 1:
        return lines[0][:160]
    return f"{len(lines)} line(s) · {lines[0][:100]}"


def _brief_args(args: dict[str, Any]) -> str:
    """Compact one-line rendering of tool args for the activity log."""
    pieces = []
    for key, value in args.items():
        text = str(value).replace("\n", " ")
        if len(text) > 60:
            text = text[:57] + "..."
        pieces.append(f"{key}={text}")
    return ", ".join(pieces)
