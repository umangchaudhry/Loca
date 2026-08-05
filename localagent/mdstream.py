"""Stream a model's answer to the terminal AND render it as Markdown.

Those two goals fight each other: Rich's Markdown renderer needs a whole document,
so Loca buffered the entire answer and printed it at the end — which, with the
shipped defaults, meant nothing but dimmed reasoning appeared while a local model
spent 30+ seconds generating. The screen looked frozen.

The compromise here is to render by BLOCK. Markdown is block-structured: a paragraph
ends at a blank line, a fenced code block at its closing fence. As soon as a block is
complete it can be rendered on its own and will never need to be redrawn — so output
appears continuously, in the terminal's real scrollback, with code highlighted.

Why not a live re-rendering region (rich.live)? It repaints by moving the cursor over
its own output, which fights the prompt_toolkit input area pinned at the bottom of the
screen (see repl._CompleteLineWriter) and leaves the transcript unusable in scrollback.
Emitting only finished, newline-terminated blocks composes with that machinery instead.
"""

from __future__ import annotations

import re

from rich.console import Console
from rich.markdown import Markdown

# A block that starts with tool-call markup is held back: local models sometimes emit
# a tool call as text, and the agent loop recovers it (see toolcalls.py) — printing it
# would show the user raw protocol noise that is about to be executed properly.
_TOOL_MARKUP = re.compile(r"^\s*(<tool_call>|<function\s*=|\[TOOL_CALLS\])", re.IGNORECASE)

_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


class MarkdownStream:
    """Feed text in as it arrives; complete Markdown blocks are printed as they form."""

    def __init__(self, console: Console):
        self.console = console
        self._buf = ""
        self.printed_any = False
        self.held_tool_markup = False

    def feed(self, text: str) -> None:
        if not text:
            return
        self._buf += text
        while True:
            block, rest = self._take_block()
            if block is None:
                return
            self._buf = rest
            self._render(block)

    def finish(self) -> str:
        """Render whatever is left (an unterminated block) and reset."""
        tail = self._buf
        self._buf = ""
        if tail.strip():
            self._render(tail)
        printed = self.printed_any
        self.printed_any = False
        return "" if printed else tail

    def discard(self) -> None:
        """Drop the buffer without printing — used when the text turned out to be a
        tool call the loop recovered."""
        self._buf = ""

    # -- internals -----------------------------------------------------
    def _take_block(self) -> tuple[str | None, str]:
        """Split off the first COMPLETE block, or (None, buf) if none is complete.

        Fence state is derived from the buffer on every scan rather than remembered:
        the buffer always begins at a block boundary, so a remembered flag would count
        the opening fence twice and "close" the block on its own opening line."""
        lines = self._buf.split("\n")
        if len(lines) < 2:
            return None, self._buf  # no newline yet: nothing can be complete
        fence: str | None = None
        consumed: list[str] = []
        for i, line in enumerate(lines[:-1]):  # the last piece has no newline yet
            consumed.append(line)
            match = _FENCE.match(line)
            if fence is None:
                if match:
                    fence = match.group(1)
                elif not line.strip() and any(c.strip() for c in consumed[:-1]):
                    # A blank line ends a paragraph (and isn't worth printing alone).
                    return "\n".join(consumed) + "\n", "\n".join(lines[i + 1:])
                continue
            if match and line.strip().startswith(fence):
                return "\n".join(consumed) + "\n", "\n".join(lines[i + 1:])
        return None, self._buf

    def _render(self, block: str) -> None:
        if not block.strip():
            return
        if _TOOL_MARKUP.match(block):
            self.held_tool_markup = True
            return
        self.console.print(Markdown(block))
        self.printed_any = True
