"""Expand ``@path`` file mentions typed in the REPL.

Text files are inlined as ``<file>`` blocks; image files are attached as
OpenAI-style ``image_url`` parts (base64 data URLs) so vision models can see
them. Tokens that don't resolve to a file (emails, @handles) are left untouched.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import NamedTuple

_MENTION = re.compile(r"(?<!\S)@([^\s]+)")
_MAX_FILE = 20_000
_IMAGE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
}


class Attachment(NamedTuple):
    """One inlined @mention. ``partial`` means the model was shown only the head of
    the file — it must not be allowed to overwrite the rest from that."""

    token: str
    partial: bool = False


def _mentioned_files(text: str, workspace: Path):
    seen: set[str] = set()
    for m in _MENTION.finditer(text):
        token = m.group(1).rstrip(".,;:)")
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


def _read_capped(path: Path) -> tuple[str, bool]:
    """The file's text, capped, plus whether it was cut. A silent cut used to be
    invisible to the model, which then "knew" a file it had only partly seen."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) <= _MAX_FILE:
        return text, False
    omitted = len(text) - _MAX_FILE
    return (
        text[:_MAX_FILE]
        + f"\n\n... [truncated {omitted} chars — this is only the beginning of the file; "
        "use read_file with start_line to see the rest] ...",
        True,
    )


def expand_mentions(text: str, workspace: str | Path) -> tuple[str, list[str]]:
    """Text-only expansion (back-compat): inline text files, ignore images."""
    ws = Path(workspace)
    attached: list[tuple[str, str]] = []
    for token, p in _mentioned_files(text, ws):
        if p.suffix.lower() in _IMAGE_MIME or _is_binary(p):
            continue
        attached.append((token, _read_capped(p)[0]))
    if not attached:
        return text, []
    blocks = "\n\n".join(f'<file path="{t}">\n{c}\n</file>' for t, c in attached)
    return f"{text}\n\n[Attached files referenced with @]\n{blocks}", [t for t, _ in attached]


def build_turn_content(text: str, workspace: str | Path):
    """Build a turn's message content from @mentions.

    Returns ``(content, attached)`` where ``content`` is a plain string when no
    images are attached, or a multimodal list (text + image_url parts) when at
    least one image is mentioned, and ``attached`` is a list of
    :class:`Attachment` (token + whether it was truncated).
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
            attached.append(Attachment(token, partial=True))  # bytes, not text
        elif _is_binary(p):
            # Inlining a binary as 20k chars of mojibake wastes context and teaches
            # the model nonsense about the file.
            text_files.append((
                token,
                f"[{token} is a binary file — not inlined. Use run_shell "
                "(file/xxd/strings) if you need to inspect it.]",
            ))
            attached.append(Attachment(token, partial=True))
        else:
            body, cut = _read_capped(p)
            text_files.append((token, body))
            attached.append(Attachment(token, partial=cut))

    augmented = text
    if text_files:
        blocks = "\n\n".join(f'<file path="{t}">\n{c}\n</file>' for t, c in text_files)
        augmented = f"{text}\n\n[Attached files referenced with @]\n{blocks}"

    if image_parts:
        return [{"type": "text", "text": augmented}, *image_parts], attached
    return augmented, attached

