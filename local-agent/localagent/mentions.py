"""Expand ``@path`` file mentions typed in the REPL.

Text files are inlined as ``<file>`` blocks; image files are attached as
OpenAI-style ``image_url`` parts (base64 data URLs) so vision models can see
them. Tokens that don't resolve to a file (emails, @handles) are left untouched.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

_MENTION = re.compile(r"(?<!\S)@([^\s]+)")
_MAX_FILE = 20_000
_IMAGE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
}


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


def expand_mentions(text: str, workspace: str | Path) -> tuple[str, list[str]]:
    """Text-only expansion (back-compat): inline text files, ignore images."""
    ws = Path(workspace)
    attached: list[tuple[str, str]] = []
    for token, p in _mentioned_files(text, ws):
        if p.suffix.lower() in _IMAGE_MIME:
            continue
        attached.append((token, p.read_text(encoding="utf-8", errors="replace")[:_MAX_FILE]))
    if not attached:
        return text, []
    blocks = "\n\n".join(f'<file path="{t}">\n{c}\n</file>' for t, c in attached)
    return f"{text}\n\n[Attached files referenced with @]\n{blocks}", [t for t, _ in attached]


def build_turn_content(text: str, workspace: str | Path):
    """Build a turn's message content from @mentions.

    Returns ``(content, attached)`` where ``content`` is a plain string when no
    images are attached, or a multimodal list (text + image_url parts) when at
    least one image is mentioned (for vision models served by LM Studio).
    """
    ws = Path(workspace)
    text_files: list[tuple[str, str]] = []
    image_parts: list[dict] = []
    attached: list[str] = []
    for token, p in _mentioned_files(text, ws):
        mime = _IMAGE_MIME.get(p.suffix.lower())
        if mime:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            image_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            attached.append(token)
        else:
            text_files.append((token, p.read_text(encoding="utf-8", errors="replace")[:_MAX_FILE]))
            attached.append(token)

    augmented = text
    if text_files:
        blocks = "\n\n".join(f'<file path="{t}">\n{c}\n</file>' for t, c in text_files)
        augmented = f"{text}\n\n[Attached files referenced with @]\n{blocks}"

    if image_parts:
        return [{"type": "text", "text": augmented}, *image_parts], attached
    return augmented, attached

