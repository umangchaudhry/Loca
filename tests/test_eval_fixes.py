"""Fixes for defects found by driving the real TUI through a pseudo-terminal.

Each test here corresponds to something observed in a recorded session:

* `web_fetch` truncated PEP 8 before the section that was asked for, with no way to
  reach the rest, so the model ran three `curl | python3 -c` pipelines instead.
* `loca -p` printed the tool trace and the answer to stdout together, and exited 0
  even when the turn had run out of steps with the task undone.
* The banner said "loading now" about a server that had just been adopted, already
  loaded, from a previous session.
* `/doctor` reported ~17.5 GB + ~33.6 GB resident against a ~33.6 GB budget, because
  the default tier skipped the memory arbiter before it had evicted anything else.
* `edit_file`'s "old_string not found" was read by the model as a permission denial;
  it told the user it had been blocked and rewrote the file with `sed -i`.
"""

import sys
from types import SimpleNamespace

import pytest


# -- web_fetch: the whole document is reachable --------------------------------

def _page(monkeypatch, text):
    import localagent.tools.web as web

    monkeypatch.setattr(
        web, "_fetch_one",
        lambda url, timeout=30, max_chars=None: {"text": text, "error": "", "title": ""},
    )


def test_find_jumps_to_a_section_of_a_long_page(make_agent, monkeypatch):
    body = ("filler " * 4000) + "Naming Conventions\nUse CapWords for classes.\n" + ("tail " * 4000)
    _page(monkeypatch, body)
    reg = make_agent().registry

    out = reg.execute("web_fetch", {"url": "https://x.test/pep", "find": "Naming Conventions"})

    assert "Use CapWords for classes." in out
    assert "chars " in out  # says which slice this is


def test_start_char_pages_through_and_says_how_to_continue(make_agent, monkeypatch):
    _page(monkeypatch, "A" * 5000 + "THE-END")
    reg = make_agent(max_output_chars=1000).registry

    first = reg.execute("web_fetch", {"url": "https://x.test/long"})
    assert "start_char=1000" in first  # tells the model how to get the rest

    middle = reg.execute("web_fetch", {"url": "https://x.test/long", "start_char": 4000})
    assert "[chars 4000-5000 of 5007]" in middle
    assert "start_char=5000" in middle

    last = reg.execute("web_fetch", {"url": "https://x.test/long", "start_char": 5000})
    assert "THE-END" in last
    assert "not shown" not in last  # the tail is complete


def test_a_missing_find_string_is_reported_not_silently_ignored(make_agent, monkeypatch):
    _page(monkeypatch, "nothing relevant here")
    reg = make_agent().registry

    out = reg.execute("web_fetch", {"url": "https://x.test/p", "find": "Naming Conventions"})

    assert "does not appear" in out


def test_start_char_past_the_end_says_so(make_agent, monkeypatch):
    _page(monkeypatch, "short page")
    reg = make_agent().registry

    out = reg.execute("web_fetch", {"url": "https://x.test/p", "start_char": 9999})

    assert "past the end" in out


# -- one-shot mode -------------------------------------------------------------

class _AnswerClient:
    max_tokens = 8192

    def __init__(self, answer="THE ANSWER", steps=0):
        self.answer = answer

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None):
        return SimpleNamespace(content=self.answer, tool_calls=None,
                               reasoning_content=None, finish_reason=None)


def test_the_answer_channel_can_be_handed_to_the_caller(make_agent, capsys):
    """With emit_answer off nothing prints the answer, so `-p` can put it on stdout
    alone; the trace stays on the agent's console (stderr in one-shot mode)."""
    agent = make_agent()
    agent.models._clients[agent.models.default_tier()] = _AnswerClient()
    agent.main.emit_answer = False

    result = agent.run_turn("what is it")

    assert result == "THE ANSWER"
    assert "THE ANSWER" not in agent.console.file.getvalue()


def test_a_step_exhausted_turn_is_marked_incomplete(make_agent):
    """`loca -p` turns this into exit code 2 — it used to exit 0 with the task
    undone, which is what both small-model one-shot runs did."""
    from localagent.tools.base import Tool

    agent = make_agent(max_steps=2)
    agent.registry.add(Tool(name="noop", description="Does nothing.",
                            parameters={"type": "object", "properties": {}},
                            run=lambda args, ctx: "ok"))

    class Looping:
        max_tokens = 8192

        def chat(self, messages, **kw):
            return SimpleNamespace(
                content=None, reasoning_content=None, finish_reason=None,
                tool_calls=[SimpleNamespace(id="c", type="function",
                                            function=SimpleNamespace(name="noop", arguments="{}"))],
            )

    agent.models._clients[agent.models.default_tier()] = Looping()
    agent.run_turn("loop forever")

    assert agent.main.incomplete is True


def test_a_finished_turn_is_not_marked_incomplete(make_agent):
    agent = make_agent()
    agent.models._clients[agent.models.default_tier()] = _AnswerClient()

    agent.run_turn("simple question")

    assert agent.main.incomplete is False


# -- banner ---------------------------------------------------------------------

def test_banner_says_ready_for_an_already_loaded_server(make_agent, tmp_path, monkeypatch):
    from localagent.cli import _banner_model_line
    from localagent.config import ModelSpec

    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "big.gguf").write_bytes(b"x" * 64)
    agent = make_agent(models={"large": ModelSpec(gguf=str(models / "big.gguf"))},
                       default_tier="large")
    monkeypatch.setattr(agent.llama, "resident_tiers", lambda: ["large"])

    line, needs_setup = _banner_model_line(agent, preloaded=["large"])

    assert needs_setup is False
    assert "ready" in line and "loading now" not in line


# -- the memory arbiter ---------------------------------------------------------

def test_the_default_tier_evicts_before_it_bypasses(tmp_path, monkeypatch):
    """The default tier still always loads, but only after everything else has been
    freed — the bypass used to sit above the eviction pass, so two big models stayed
    resident far over the GPU budget."""
    import time

    from tests.test_servers import _FakeProc, _fixed_budget, _health_ok, _mgr, _spec
    from localagent import servers
    from localagent.config import Config

    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    _fixed_budget(monkeypatch, 4 * 1024**3)  # room for one of these servers, not two
    mgr = _mgr(Config(default_tier="large"), tmp_path)

    mgr.ensure("small", _spec(tmp_path, "small.gguf", ctx=8192))
    mgr.mark_used("small")  # used seconds ago: not an idle victim
    assert "small" in mgr._servers

    mgr.start("large", _spec(tmp_path, "big.gguf", ctx=8192))

    assert "small" not in mgr._servers          # freed first...
    assert mgr._servers["large"].effective_ctx == 8192  # ...and the default still loads
    del time


# -- edit_file's not-found message ---------------------------------------------

@pytest.fixture(autouse=True)
def _no_tty(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))


def test_a_failed_edit_says_it_was_not_a_permission_problem(make_agent, tmp_path):
    target = tmp_path / "app.py"
    target.write_text("def parse(x):\n    return x\n", encoding="utf-8")
    reg = make_agent(permission_mode="auto").registry
    reg.execute("read_file", {"path": str(target)})

    out = reg.execute("edit_file", {"path": str(target),
                                    "old_string": "def missing():", "new_string": "x"})

    assert "NOT FOUND" in out
    assert "not a permission problem" in out
    assert "Nothing was blocked" in out


def test_a_failed_edit_names_a_whitespace_mismatch(make_agent, tmp_path):
    target = tmp_path / "app.py"
    target.write_text("def parse(x):\n    return x\n", encoding="utf-8")
    reg = make_agent(permission_mode="auto").registry
    reg.execute("read_file", {"path": str(target)})

    # The classic failure: read_file's line-number column copied into old_string.
    out = reg.execute("edit_file", {"path": str(target),
                                    "old_string": "     2\t    return x",
                                    "new_string": "    return 0"})

    assert "NOT FOUND" in out
    assert "line-number prefix" in out
