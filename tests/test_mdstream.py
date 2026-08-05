"""Block-by-block markdown streaming.

With the shipped defaults (stream=True, render_markdown=True) the answer was buffered
and printed only at the end, so a 30-second local generation showed nothing but dimmed
reasoning. Blocks are now rendered as they complete.
"""

import io

from rich.console import Console

from localagent.mdstream import MarkdownStream


def _stream():
    console = Console(file=io.StringIO(), force_terminal=False, width=80, highlight=False)
    return MarkdownStream(console), console


def _out(console):
    return console.file.getvalue()


def test_a_paragraph_appears_as_soon_as_it_is_complete():
    md, console = _stream()

    md.feed("The parser reads ")
    md.feed("the header first.")
    assert _out(console) == ""  # incomplete: no terminator yet

    md.feed("\n\n")
    assert "parser reads the header first" in _out(console)


def test_a_second_paragraph_does_not_reprint_the_first():
    md, console = _stream()

    md.feed("First point.\n\nSecond point.\n\n")

    out = _out(console)
    assert out.count("First point") == 1
    assert out.count("Second point") == 1


def test_a_fenced_block_is_held_until_its_closing_fence():
    md, console = _stream()

    md.feed("```python\ndef f():\n")
    md.feed("    return 1\n")
    assert _out(console) == ""  # a half-written code block must not render

    md.feed("```\n")
    assert "def f" in _out(console) and "return 1" in _out(console)


def test_a_blank_line_inside_a_fence_does_not_split_it():
    md, console = _stream()

    md.feed("```\nline1\n\nline2\n```\n")

    out = _out(console)
    assert "line1" in out and "line2" in out


def test_tilde_fences_work_too():
    md, console = _stream()

    md.feed("~~~\ncode here\n~~~\n")

    assert "code here" in _out(console)


def test_finish_renders_an_unterminated_tail():
    md, console = _stream()

    md.feed("A final thought with no trailing newline")
    assert _out(console) == ""

    md.finish()
    assert "final thought" in _out(console)


def test_finish_is_idempotent_and_resets():
    md, console = _stream()
    md.feed("Something.\n\n")

    md.finish()
    md.finish()

    assert _out(console).count("Something") == 1


def test_markdown_is_actually_rendered_not_echoed():
    md, console = _stream()

    md.feed("# A heading\n\n- item one\n- item two\n\n")

    out = _out(console)
    assert "#" not in out  # the heading marker is rendered away
    assert "A heading" in out
    assert "item one" in out


def test_a_block_of_tool_call_markup_is_held_back():
    """A local model that emits a tool call as text has it recovered by the agent loop;
    showing the raw markup would be protocol noise for something about to run properly."""
    md, console = _stream()

    md.feed('<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>\n\n')

    assert _out(console) == ""
    assert md.held_tool_markup is True


def test_discard_drops_the_buffer():
    md, console = _stream()
    md.feed("partial text that turned out to be a tool call")

    md.discard()
    md.finish()

    assert _out(console) == ""


def test_chunk_boundaries_do_not_matter():
    """Deltas arrive in whatever sizes the server sends — one character at a time is
    a legitimate case."""
    text = "# Title\n\nSome prose here.\n\n```py\nx = 1\n```\n\nDone.\n\n"
    md, console = _stream()

    for char in text:
        md.feed(char)
    md.finish()

    out = _out(console)
    for expected in ("Title", "Some prose here", "x = 1", "Done."):
        assert expected in out, expected
    assert out.count("Some prose here") == 1
