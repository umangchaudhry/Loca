"""Turn a PDF into text a local model can read.

A hosted model is handed a PDF's bytes and reads them itself; a local GGUF model
cannot, so Loca extracts the text in Python. ``read_file`` and ``@``-mentions both
come through here, so a PDF reads the same whichever way it reaches the model.
"""

from __future__ import annotations

from pathlib import Path


class PdfError(Exception):
    """The PDF could not be turned into text; ``str(exc)`` says why and what to do."""


def pdf_text(path: Path) -> str:
    """The PDF's text, page by page, under a one-line header.

    Raises :class:`PdfError` when no PDF library is importable or the file cannot
    be parsed. A page that yields nothing (a scan, a pure image) says so in place.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # older package name
        except ImportError:
            raise PdfError(
                f"{path} is a PDF, but no PDF library is installed. Run "
                "`pip install pypdf` to read PDFs, or convert it to text first."
            ) from None
    try:
        pages = PdfReader(str(path)).pages
        blocks = [f"PDF {path} — {len(pages)} page(s)"]
        for i, page in enumerate(pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except Exception as exc:  # one bad page must not lose the others
                text = f"(could not extract page {i}: {exc})"
            blocks.append(f"--- page {i} ---\n{text or '(no extractable text)'}")
    except Exception as exc:
        raise PdfError(f"Error reading PDF {path}: {type(exc).__name__}: {exc}") from exc
    return "\n\n".join(blocks)
