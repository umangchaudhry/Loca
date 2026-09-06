"""Handling for local reasoning models that emit <think>...</think> blocks
(DeepSeek-R1, QwQ, etc.).

We keep reasoning out of the persisted conversation (it wastes context and
confuses later turns) but can still show it, dimmed, while streaming.
"""

from __future__ import annotations

import re

_BLOCK_RE = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_OPEN_RE = re.compile(r"<(?:think|thinking|reasoning)>", re.IGNORECASE)
_CLOSE_RE = re.compile(r"</(?:think|thinking|reasoning)>", re.IGNORECASE)


def strip_reasoning(text: str | None) -> tuple[str, str]:
    """Return (answer_without_reasoning, reasoning_text)."""
    if not text:
        return text or "", ""
    reasoning = "\n".join(m.group(0) for m in _BLOCK_RE.finditer(text))
    clean = _BLOCK_RE.sub("", text).strip()
    return clean, reasoning


def strip_reasoning_tags(text: str) -> str:
    """Drop bare <think>/</think> markers from text that is ALREADY known to be
    reasoning. llama.cpp returns a model's thinking in a separate
    ``reasoning_content`` field, and some chat templates leave the opening marker
    inside it — which showed up in the transcript as a lone "<think>" line."""
    if not text:
        return text
    return _CLOSE_RE.sub("", _OPEN_RE.sub("", text))


def _split_partial(s: str) -> tuple[str, str]:
    """Split off a trailing fragment that might be the start of a tag like '<thi'."""
    i = s.rfind("<")
    if i == -1:
        return s, ""
    tail = s[i:]
    if ">" in tail:  # the '<' already closed — not a partial tag
        return s, ""
    return s[:i], tail


class ReasoningFilter:
    """Stateful splitter for streamed deltas.

    ``feed`` returns a list of ``(text, is_reasoning)`` segments, correctly
    handling tags that straddle chunk boundaries.
    """

    def __init__(self) -> None:
        self.buf = ""
        self.in_think = False

    def feed(self, delta: str) -> list[tuple[str, bool]]:
        self.buf += delta
        emits: list[tuple[str, bool]] = []
        while True:
            if not self.in_think:
                m = _OPEN_RE.search(self.buf)
                if m:
                    if m.start() > 0:
                        emits.append((self.buf[: m.start()], False))
                    self.buf = self.buf[m.end():]
                    self.in_think = True
                    continue
                safe, hold = _split_partial(self.buf)
                if safe:
                    emits.append((safe, False))
                self.buf = hold
                return emits
            else:
                m = _CLOSE_RE.search(self.buf)
                if m:
                    if m.start() > 0:
                        emits.append((self.buf[: m.start()], True))
                    self.buf = self.buf[m.end():]
                    self.in_think = False
                    continue
                safe, hold = _split_partial(self.buf)
                if safe:
                    emits.append((safe, True))
                self.buf = hold
                return emits

    def flush(self) -> list[tuple[str, bool]]:
        if not self.buf:
            return []
        out = [(self.buf, self.in_think)]
        self.buf = ""
        return out
