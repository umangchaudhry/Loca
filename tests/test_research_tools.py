"""Tests for the web/research tools and the ask_user tool.

Network and interactive I/O are monkeypatched out — these are hermetic.
"""

import io
import sys
from types import SimpleNamespace

import pytest
from rich.console import Console

from localagent.tools import web
from localagent.tools import agents as ag
import localagent.permissions as perms
import localagent.repl as repl


@pytest.fixture(autouse=True)
def _reset_search_cfg():
    """Keep search-provider state from leaking between tests (it's a module global)."""
    saved = dict(web._SEARCH_CFG)
    web._SEARCH_CFG.update({"provider": "duckduckgo", "tavily": "", "brave": "", "serpapi": ""})
    yield
    web._SEARCH_CFG.clear()
    web._SEARCH_CFG.update(saved)


def make_ctx(core=None, max_chars=16000):
    """A minimal ToolContext stand-in (enough for the tools under test)."""
    return SimpleNamespace(
        console=Console(file=io.StringIO(), force_terminal=False),
        config=SimpleNamespace(max_output_chars=max_chars),
        core=core,
        truncate=lambda text: text
        if len(text) <= max_chars
        else text[: max_chars // 2] + text[-max_chars // 2 :],
    )


# --- web_search -------------------------------------------------------------

def test_web_search_includes_snippets(monkeypatch):
    fake = [
        {"title": "Title A", "href": "https://a.example", "body": "snippet A"},
        {"title": "Title B", "href": "https://b.example", "body": ""},
    ]
    monkeypatch.setattr(web, "_search", lambda q, n: fake)
    out = web._web_search({"query": "x", "max_results": 5}, make_ctx())
    assert "Title A" in out and "https://a.example" in out and "snippet A" in out
    assert "Title B" in out  # listed even with no snippet


def test_web_search_no_results(monkeypatch):
    monkeypatch.setattr(web, "_search", lambda q, n: [])
    assert "No results" in web._web_search({"query": "zzz"}, make_ctx())


def test_search_falls_back_to_html_when_library_missing(monkeypatch):
    monkeypatch.setattr(web, "_search_library", lambda q, n: None)
    monkeypatch.setattr(web, "_search_html", lambda q, n: [{"title": "H", "href": "u", "body": ""}])
    assert web._search("q", 3)[0]["title"] == "H"


def test_search_falls_back_on_library_error(monkeypatch):
    def boom(q, n):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(web, "_search_library", boom)
    monkeypatch.setattr(web, "_search_html", lambda q, n: [{"title": "H", "href": "u", "body": ""}])
    assert web._search("q", 3)[0]["title"] == "H"


# --- search providers -------------------------------------------------------

def test_apply_search_config_auto_picks_keyed_provider():
    cfg = SimpleNamespace(
        search_provider="auto", tavily_api_key="tav-key", brave_api_key="", serpapi_api_key=""
    )
    web.apply_search_config(cfg)
    assert web._SEARCH_CFG["provider"] == "tavily" and web._SEARCH_CFG["tavily"] == "tav-key"


def test_apply_search_config_defaults_to_duckduckgo(monkeypatch):
    for var in ("TAVILY_API_KEY", "BRAVE_API_KEY", "SERPAPI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    cfg = SimpleNamespace(
        search_provider="auto", tavily_api_key="", brave_api_key="", serpapi_api_key=""
    )
    web.apply_search_config(cfg)
    assert web._SEARCH_CFG["provider"] == "duckduckgo"


def test_search_uses_keyed_provider(monkeypatch):
    web._SEARCH_CFG.update(provider="tavily", tavily="k")
    monkeypatch.setattr(
        web, "_search_tavily",
        lambda q, n, key: [{"title": "T", "href": "https://t.example", "body": "from tavily"}],
    )
    # If the keyed provider works, DuckDuckGo must not be consulted.
    monkeypatch.setattr(web, "_search_library", lambda q, n: [{"title": "DDG", "href": "x", "body": ""}])
    out = web._search("q", 3)
    assert out and out[0]["body"] == "from tavily"


def test_search_falls_back_when_keyed_provider_errors(monkeypatch):
    web._SEARCH_CFG.update(provider="brave", brave="k")

    def boom(q, n, key):
        raise RuntimeError("402 quota")

    monkeypatch.setattr(web, "_search_brave", boom)
    monkeypatch.setattr(web, "_search_library", lambda q, n: [{"title": "DDG", "href": "u", "body": ""}])
    out = web._search("q", 3)
    assert out and out[0]["title"] == "DDG"  # degraded to DuckDuckGo, didn't crash


def test_search_tavily_parses_results(monkeypatch):
    payload = {"results": [{"title": "A", "url": "https://a", "content": "body A"}]}
    monkeypatch.setattr(
        web.httpx, "post",
        lambda *a, **k: SimpleNamespace(json=lambda: payload, raise_for_status=lambda: None),
    )
    out = web._search_tavily("q", 5, "key")
    assert out == [{"title": "A", "href": "https://a", "body": "body A"}]


def test_search_brave_parses_results(monkeypatch):
    payload = {"web": {"results": [{"title": "B", "url": "https://b", "description": "snip"}]}}
    monkeypatch.setattr(
        web.httpx, "get",
        lambda *a, **k: SimpleNamespace(json=lambda: payload, raise_for_status=lambda: None),
    )
    out = web._search_brave("q", 5, "key")
    assert out == [{"title": "B", "href": "https://b", "body": "snip"}]


# --- browser_fetch ----------------------------------------------------------

def test_browser_fetch_degrades_without_playwright(monkeypatch):
    # Force the "Playwright not importable" path (hermetic — no browser, no network):
    # the tool must return a helpful install hint, never raise.
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    out = web._browser_fetch({"url": "https://example.com"}, make_ctx())
    assert isinstance(out, str) and "playwright" in out.lower()


# --- deep_research ----------------------------------------------------------

def test_deep_research_dedupes_fetches_and_cites(monkeypatch):
    # Both queries return the same two URLs → should dedupe to two sources.
    monkeypatch.setattr(
        web, "_search",
        lambda q, n: [
            {"title": "Doc1", "href": "https://one.example", "body": "b1"},
            {"title": "Doc2", "href": "https://two.example", "body": "b2"},
        ],
    )
    monkeypatch.setattr(
        web, "_fetch_one",
        lambda url, timeout=30, max_chars=None: {"url": url, "text": f"BODY OF {url}", "error": ""},
    )
    out = web._deep_research(
        {"query": "main q", "subqueries": ["sub q"], "max_pages": 5}, make_ctx()
    )
    assert "SOURCES:" in out
    assert "[1]" in out and "[2]" in out
    assert "https://one.example" in out and "https://two.example" in out
    assert "BODY OF https://one.example" in out
    assert out.count("=== Source") == 2  # deduped across the two queries
    assert "synthesize" in out.lower()


def test_deep_research_no_results(monkeypatch):
    monkeypatch.setattr(web, "_search", lambda q, n: [])
    assert "No search results" in web._deep_research({"query": "nothing"}, make_ctx())


def test_deep_research_handles_fetch_errors(monkeypatch):
    monkeypatch.setattr(
        web, "_search",
        lambda q, n: [{"title": "T", "href": "https://x.example", "body": ""}],
    )
    monkeypatch.setattr(
        web, "_fetch_one",
        lambda url, timeout=30, max_chars=None: {"url": url, "text": "", "error": "Timeout"},
    )
    assert "could not fetch: Timeout" in web._deep_research({"query": "q"}, make_ctx())


def test_deep_research_requires_query():
    assert "required" in web._deep_research({"query": "  "}, make_ctx()).lower()


# --- ask_user ---------------------------------------------------------------

def test_ask_user_requires_question():
    assert "required" in ag._ask_user({"question": "  "}, make_ctx()).lower()


def test_ask_user_refuses_in_subagent():
    ctx = make_ctx(core=SimpleNamespace(current_depth=lambda: 1))
    assert "sub-agents cannot ask" in ag._ask_user({"question": "q"}, ctx)


def test_ask_user_non_interactive(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(perms, "ANSWERS_WITHOUT_TTY", False)
    assert "non-interactive" in ag._ask_user({"question": "q"}, make_ctx())


def test_ask_user_asks_a_front_end_that_answers_without_a_terminal(monkeypatch):
    """The Mac app's web server runs under nohup: no TTY, but the browser answers."""
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(perms, "ANSWERS_WITHOUT_TTY", True)
    monkeypatch.setattr(ag.Prompt, "ask", lambda *a, **k: "from the browser")
    assert ag._ask_user({"question": "q"}, make_ctx()) == "The user answered: from the browser"


def test_ask_user_free_text(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(ag.Prompt, "ask", lambda *a, **k: "  my answer ")
    assert ag._ask_user({"question": "q"}, make_ctx()) == "The user answered: my answer"


def test_ask_user_option_selected(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(repl, "select", lambda console, title, options, default=0: 0)
    out = ag._ask_user({"question": "q", "options": ["red", "blue"]}, make_ctx())
    assert out == "The user chose: red"


def test_ask_user_other_option_falls_through_to_free_text(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    # Return the last menu entry, which is the "Other" choice.
    monkeypatch.setattr(repl, "select", lambda console, title, options, default=0: len(options) - 1)
    monkeypatch.setattr(ag.Prompt, "ask", lambda *a, **k: "custom")
    out = ag._ask_user({"question": "q", "options": ["red", "blue"]}, make_ctx())
    assert out == "The user answered: custom"


def test_ask_user_dismissed(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(repl, "select", lambda *a, **k: None)
    assert "dismissed" in ag._ask_user({"question": "q", "options": ["a", "b"]}, make_ctx())


# --- registration -----------------------------------------------------------

def test_research_and_ask_tools_registered(make_agent):
    agent = make_agent()
    names = agent.registry.names()
    for t in ("ask_user", "web_search", "web_fetch", "browser_fetch", "deep_research"):
        assert t in names
