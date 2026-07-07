"""read_file beyond text: images are loaded for a vision model (or refused with a
clear message when none is configured), and PDFs degrade gracefully without a lib.
"""

import json
import sys
import types

import pytest

from localagent.config import ModelSpec

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32  # enough bytes; content isn't validated


def _make_pdf(text: str) -> bytes:
    """Build a minimal valid single-page PDF with one line of extractable text,
    computing byte-accurate xref offsets. Avoids needing a PDF-authoring library."""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    ]
    stream = b"BT /F1 24 Tf 72 700 Td (" + text.encode("latin-1") + b") Tj ET"
    objs.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref_pos = len(out)
    n = len(objs) + 1
    out += b"xref\n0 " + str(n).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        out += ("%010d 00000 n \n" % off).encode()
    out += b"trailer\n<< /Size " + str(n).encode() + b" /Root 1 0 R >>\nstartxref\n"
    out += str(xref_pos).encode() + b"\n%%EOF"
    return bytes(out)


def _tc(name, args):
    return types.SimpleNamespace(
        id="c1", type="function",
        function=types.SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _msg(content=None, tool_calls=None):
    return types.SimpleNamespace(content=content, tool_calls=tool_calls)


class FakeClient:
    max_tokens = 8192  # mirrors LLMClient's attribute (base for effort scaling)

    def __init__(self, scripted):
        self.scripted = scripted
        self.i = 0

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None):
        m = self.scripted[min(self.i, len(self.scripted) - 1)]
        self.i += 1
        return m


def test_image_without_vision_model_is_refused_clearly(make_agent, tmp_path):
    (tmp_path / "shot.png").write_bytes(_PNG)
    res = make_agent().registry.execute("read_file", {"path": "shot.png"})
    assert "vision" in res.lower()
    assert "Not loaded" in res


def test_image_is_injected_into_conversation_for_a_vision_model(make_agent, tmp_path):
    (tmp_path / "diagram.png").write_bytes(_PNG)
    # A tier that declares vision capability (mmproj) and is the configured vision tier.
    agent = make_agent(
        models={"default": ModelSpec(model="vl", mmproj="/fake-mmproj.gguf")},
        vision_tier="default",
    )
    tier = agent.models.default_tier()
    agent.models._clients[tier] = FakeClient([
        _msg(tool_calls=[_tc("read_file", {"path": "diagram.png"})]),
        _msg(content="I can see the diagram."),
    ])

    agent.run_turn("look at diagram.png")

    img_turns = [
        m for m in agent.main.messages
        if m.get("role") == "user" and isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
    ]
    assert img_turns, "the image was not folded into the conversation"
    url = img_turns[0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")


def test_pdf_without_a_library_degrades_gracefully(make_agent, tmp_path, monkeypatch):
    # Force "no PDF library" regardless of what's installed in the dev env.
    monkeypatch.setitem(sys.modules, "pypdf", None)
    monkeypatch.setitem(sys.modules, "PyPDF2", None)
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.4 not-a-real-pdf")
    res = make_agent().registry.execute("read_file", {"path": "doc.pdf"})
    assert "pip install pypdf" in res


def test_pdf_text_is_extracted_when_a_library_is_present(make_agent, tmp_path):
    pytest.importorskip("pypdf")  # skip cleanly if the optional dep isn't installed
    (tmp_path / "doc.pdf").write_bytes(_make_pdf("Hello PDF"))
    res = make_agent().registry.execute("read_file", {"path": "doc.pdf"})
    assert "Hello PDF" in res
    assert "page 1" in res.lower()
