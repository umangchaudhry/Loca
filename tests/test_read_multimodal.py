"""read_file beyond text: images are loaded for a vision model (or refused with a
clear message when none is configured), and PDFs degrade gracefully without a lib.
"""

import json
import sys
import types

import pytest

from localagent.config import ModelSpec

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32  # enough bytes; content isn't validated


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
             max_tokens=None, on_progress=None):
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


def test_pdf_text_is_extracted_when_a_library_is_present(make_agent, make_pdf, tmp_path):
    pytest.importorskip("pypdf")  # skip cleanly if the optional dep isn't installed
    (tmp_path / "doc.pdf").write_bytes(make_pdf("Hello PDF"))
    res = make_agent().registry.execute("read_file", {"path": "doc.pdf"})
    assert "Hello PDF" in res
    assert "page 1" in res.lower()


def test_read_file_advertises_pdfs_so_the_model_does_not_shell_out():
    """The description said "Read a UTF-8 text file", so handed a PDF the model reached
    for `pdftotext` (not installed) and `strings` instead of the tool that could read it."""
    from localagent.tools.files import TOOLS

    desc = next(t.description for t in TOOLS if t.name == "read_file")
    assert "pdf" in desc.lower()


def test_a_pdf_can_be_paged_through_by_line(make_agent, make_pdf, tmp_path):
    pytest.importorskip("pypdf")
    (tmp_path / "doc.pdf").write_bytes(make_pdf("Hello PDF"))
    res = make_agent().registry.execute("read_file", {"path": "doc.pdf", "end_line": 1})
    assert "page(s)" in res and "Hello PDF" not in res  # header only
    assert "call read_file again with start_line" in res
