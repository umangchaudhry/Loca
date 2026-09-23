"""The browser-side Markdown renderer in static/app.js.

It is pure string code (no DOM), so node can run the very source the page ships.
Model output is untrusted, so these tests also pin that nothing the model writes
reaches the page as HTML — the renderer's one security property.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[1] / "static" / "app.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node to run app.js")


def render(md: str) -> str:
    src = APP_JS.read_text(encoding="utf-8")
    section = src[src.index("// ── markdown") : src.index("function closeText")]
    script = section + f"\nprocess.stdout.write(markdown({json.dumps(md)}));"
    return subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True).stdout


TABLE = """| Feature | Needs |
|---|:---:|
| **Bills** | 1-2k words <br>• chunk |
| UX | web |
"""


def test_a_gfm_table_becomes_a_table():
    """Comparisons came out as a wall of pipes with a literal `<br>` in every cell."""
    html = render(TABLE)
    assert html.count("<table>") == 1 and html.count("<tr>") == 3
    assert "<th>Feature</th>" in html and '<th class="c">Needs</th>' in html
    assert "<td><strong>Bills</strong></td>" in html
    assert '<td class="c">1-2k words <br>• chunk</td>' in html
    assert "|" not in html


def test_the_model_cannot_inject_html():
    html = render("| a |\n|---|\n| <img src=x onerror=alert(1)> |\n\n<script>x</script> <br>")
    assert "<img" not in html and "<script" not in html
    assert "<td>&lt;img src=x onerror=alert(1)&gt;</td>" in html
    assert html.endswith("<p>&lt;script&gt;x&lt;/script&gt; <br></p>")


def test_br_variants_break_lines_anywhere():
    assert render("a<br>b<BR/>c<br />d") == "<p>a<br>b<br>c<br>d</p>"


def test_ragged_rows_pad_and_escaped_pipes_stay_literal():
    html = render("| a | b |\n|---:|---|\n| only |\n| x \\| y | z | extra |")
    assert '<th class="r">a</th>' in html
    assert '<td class="r">only</td><td></td>' in html
    assert '<td class="r">x | y</td><td>z</td></tr>' in html  # "extra" is clipped


def test_pipes_without_a_delimiter_row_are_prose_and_a_lone_rule_is_an_hr():
    html = render("x | y\n\n---\n\n| a |\nnot a rule")
    assert "<table>" not in html
    assert "<p>x | y</p><hr><p>| a |</p><p>not a rule</p>" == html


def test_a_table_closes_a_list_and_the_rest_of_the_renderer_still_works():
    html = render("- item\n| h |\n|---|\n| c |\n# Title\n```py\nx = 1\n```")
    assert html.startswith('<ul><li>item</li></ul><div class="tablewrap"><table>')
    assert "<h2>Title</h2>" in html
    assert html.endswith('<pre><code data-lang="py">x = 1</code></pre>')
