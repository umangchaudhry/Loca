"""Expand ``@path`` file mentions typed in the REPL.

Text files are inlined as ``<file>`` blocks; a PDF is inlined as its extracted text
(a local model can't read PDF bytes); image files are attached as OpenAI-style
``image_url`` parts (base64 data URLs) so vision models can see them; any other
binary is described, not dumped. Tokens that don't resolve to a file (emails,
@handles) are left untouched.

A path with spaces in it is written quoted — ``@"My Notes/todo.md"`` — since a
bare token ends at the first space.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import NamedTuple

from .pdftext import PdfError, pdf_text

_MENTION = re.compile(r'(?<!\S)@(?:"([^"\n]+)"|([^\s]+))')
_MAX_FILE = 20_000
_IMAGE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
}


class Attachment(NamedTuple):
    """One @mention and what the model was actually given for it."""

    token: str
    kind: str = "text"  # text | pdf | image | binary
    cut: bool = False  # only the head of the text was inlined

    @property
    def partial(self) -> bool:
        """True unless the model saw the whole file as text. Extracted PDF text,
        pixels or a one-line description are not the file's bytes, so none of them
        may license overwriting it."""
        return self.cut or self.kind != "text"

    def describe(self) -> str:
        """``token (what the model got)`` for the ``(attached: …)`` line. A PDF used to
        be labelled "(truncated)" when nothing of it had been shown at all."""
        note = {"pdf": "pdf text", "image": "image", "binary": "binary, not inlined"}
        what = note.get(self.kind, "")
        if self.cut:
            what = f"{what}, truncated" if what else "truncated"
        return f"{self.token} ({what})" if what else self.token


def _mentioned_files(text: str, workspace: Path):
    seen: set[str] = set()
    for m in _MENTION.finditer(text):
        # Only a bare token gets its trailing punctuation trimmed: inside quotes
        # every character is part of the path.
        token = m.group(1) if m.group(1) is not None else m.group(2).rstrip(".,;:)")
        if token in seen:
            continue
        p = Path(token).expanduser()
        if not p.is_absolute():
            p = workspace / token
        if p.is_file():
            seen.add(token)
            yield token, p


def _is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return b"\x00" in fh.read(8192)
    except OSError:
        return False


def _cap(text: str) -> tuple[str, bool]:
    """``text`` capped at ``_MAX_FILE`` chars, plus whether it was cut. A silent cut
    used to be invisible to the model, which then "knew" a file it had only partly seen."""
    if len(text) <= _MAX_FILE:
        return text, False
    omitted = len(text) - _MAX_FILE
    return (
        text[:_MAX_FILE]
        + f"\n\n... [truncated {omitted} chars — this is only the beginning of the file; "
        "use read_file with start_line to see the rest] ...",
        True,
    )


def _inline(p: Path, token: str) -> tuple[str, Attachment]:
    """The ``<file>`` body for a non-image mention, and its :class:`Attachment`."""
    if p.suffix.lower() == ".pdf":
        # Checked before the NUL-byte sniff: a PDF *is* binary, but it has text in it,
        # and telling the model to go run `strings` on it sent it looking for pdftotext.
        try:
            body, cut = _cap(pdf_text(p))
        except PdfError as exc:
            return f"[{exc}]", Attachment(token, "pdf")
        return body, Attachment(token, "pdf", cut)
    if _is_binary(p):
        # Inlining a binary as 20k chars of mojibake wastes context and teaches the
        # model nonsense about the file.
        return (
            f"[{token} is a binary file — not inlined. Use run_shell "
            "(file/xxd/strings) if you need to inspect it.]",
            Attachment(token, "binary"),
        )
    body, cut = _cap(p.read_text(encoding="utf-8", errors="replace"))
    return body, Attachment(token, "text", cut)


def expand_mentions(text: str, workspace: str | Path) -> tuple[str, list[str]]:
    """Text-only expansion (back-compat): inline text and PDF text, ignore the rest."""
    ws = Path(workspace)
    attached: list[tuple[str, str]] = []
    for token, p in _mentioned_files(text, ws):
        if p.suffix.lower() in _IMAGE_MIME:
            continue
        body, att = _inline(p, token)
        if att.kind == "binary":
            continue
        attached.append((token, body))
    if not attached:
        return text, []
    blocks = "\n\n".join(f'<file path="{t}">\n{c}\n</file>' for t, c in attached)
    return f"{text}\n\n[Attached files referenced with @]\n{blocks}", [t for t, _ in attached]


def build_turn_content(text: str, workspace: str | Path):
    """Build a turn's message content from @mentions.

    Returns ``(content, attached)`` where ``content`` is a plain string when no
    images are attached, or a multimodal list (text + image_url parts) when at
    least one image is mentioned, and ``attached`` is a list of
    :class:`Attachment` (token + what the model was given).
    """
    ws = Path(workspace)
    text_files: list[tuple[str, str]] = []
    image_parts: list[dict] = []
    attached: list[Attachment] = []
    for token, p in _mentioned_files(text, ws):
        mime = _IMAGE_MIME.get(p.suffix.lower())
        if mime:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            image_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            attached.append(Attachment(token, "image"))  # pixels, not text
            continue
        body, att = _inline(p, token)
        text_files.append((token, body))
        attached.append(att)

    augmented = text
    if text_files:
        blocks = "\n\n".join(f'<file path="{t}">\n{c}\n</file>' for t, c in text_files)
        augmented = f"{text}\n\n[Attached files referenced with @]\n{blocks}"

    if image_parts:
        return [{"type": "text", "text": augmented}, *image_parts], attached
    return augmented, attached
