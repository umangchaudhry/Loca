"""Markup-safe printing helpers.

Rich interprets ``[...]`` in printed strings as style markup, and a closing tag
with no matching opener raises ``rich.errors.MarkupError``. Everything Loca
displays is full of text it does not control — model output, tool arguments,
file contents, exception messages — and a single ``[/INST]`` (a common local-model
artifact), a regex like ``[/\\]``, or a file containing Rich markup would abort
the turn mid-step.

The convention in this codebase: styling markup is written literally in the
f-string; every interpolation of text Loca did not author goes through
:func:`safe`, or is handed to Rich as a :class:`rich.text.Text` object (Text is
never parsed as markup). Raw streaming uses ``markup=False`` instead.
"""

from __future__ import annotations

from typing import Any

from rich.markup import escape


def safe(value: Any) -> str:
    """Escape untrusted text so Rich renders it literally."""
    return escape(str(value))


def err_line(exc: BaseException, prefix: str = "Error") -> str:
    """A red one-line error report that can't itself raise a MarkupError."""
    return f"[red]{prefix}: {type(exc).__name__}: {safe(exc)}[/red]"
