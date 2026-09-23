"""Web tools: search, fetch a URL as text, render JS pages, and a deep-research
aggregator.

These reach out to the network even though the model runs locally. Disable them
all by setting ``enable_web = false`` in loca.toml.

Search is pluggable. With an API key for a keyed provider (Tavily, Brave, or
SerpAPI) it uses that for higher-quality, rate-limit-resistant results; otherwise
it falls back to keyless DuckDuckGo — the ``ddgs`` library (maintained successor
to ``duckduckgo_search``) when installed, else scraping DuckDuckGo's HTML endpoint.
Select the provider with ``search_provider`` in loca.toml (default "auto" picks the
first provider whose key is present) and set keys there or via env.

``web_fetch`` retrieves static HTML (fast, no JavaScript). ``browser_fetch`` drives
a headless Chromium via Playwright to render JS-heavy pages — interactive directory
search tools, single-page apps — that return little useful HTML to a plain fetch.
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import urllib.parse
from typing import Any

import httpx

from .base import Tool, ToolContext

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) loca-agent/0.1"

# Resolved search backend, set by :func:`apply_search_config` at registry build.
# Default keeps tests/standalone calls deterministic: keyless DuckDuckGo.
_SEARCH_CFG: dict[str, str] = {"provider": "duckduckgo", "tavily": "", "brave": "", "serpapi": ""}


def apply_search_config(config: Any) -> None:
    """Resolve the search provider + API keys from Config (falling back to env vars)
    and store them for ``_search``. Called when the tool registry is built."""
    prov = (getattr(config, "search_provider", "") or "auto").lower()
    tavily = getattr(config, "tavily_api_key", "") or os.environ.get("TAVILY_API_KEY", "")
    brave = getattr(config, "brave_api_key", "") or os.environ.get("BRAVE_API_KEY", "")
    serpapi = getattr(config, "serpapi_api_key", "") or os.environ.get("SERPAPI_API_KEY", "")
    if prov == "auto":  # first keyed provider with a key wins, else keyless DDG
        prov = "tavily" if tavily else "brave" if brave else "serpapi" if serpapi else "duckduckgo"
    _SEARCH_CFG.update(provider=prov, tavily=tavily, brave=brave, serpapi=serpapi)


def _html_to_text(html: str) -> str:
    try:
        from bs4 import BeautifulSoup  # optional dependency
    except ModuleNotFoundError:
        # Crude fallback: strip tags.
        text = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
        text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return re.sub(r"\n{3,}", "\n\n", soup.get_text("\n")).strip()


# --- search -----------------------------------------------------------------

def _search_library(query: str, max_results: int) -> list[dict[str, str]] | None:
    """Search via the ddgs/duckduckgo_search library. Returns a list of
    ``{title, href, body}`` dicts, or ``None`` if no such library is installed."""
    try:
        try:
            from ddgs import DDGS  # maintained package name
        except ModuleNotFoundError:
            from duckduckgo_search import DDGS  # older package name
    except ModuleNotFoundError:
        return None
    out: list[dict[str, str]] = []
    for r in DDGS().text(query, max_results=max_results) or []:
        out.append(
            {
                "title": (r.get("title") or "").strip(),
                "href": r.get("href") or r.get("url") or "",
                "body": (r.get("body") or "").strip(),
            }
        )
    return out


def _search_html(query: str, max_results: int) -> list[dict[str, str]]:
    """Fallback: scrape DuckDuckGo's HTML endpoint (titles + URLs, no snippets)."""
    url = "https://duckduckgo.com/html/?q=" + urllib.parse.quote(query)
    resp = httpx.get(url, headers={"User-Agent": _UA}, follow_redirects=True, timeout=30)
    resp.raise_for_status()
    out: list[dict[str, str]] = []
    pattern = re.compile(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
    for href, title in pattern.findall(resp.text):
        title_text = re.sub(r"<[^>]+>", "", title).strip()
        # DuckDuckGo wraps the real URL in a redirect; unwrap if present.
        m = re.search(r"uddg=([^&]+)", href)
        link = urllib.parse.unquote(m.group(1)) if m else href
        out.append({"title": title_text, "href": link, "body": ""})
        if len(out) >= max_results:
            break
    return out


def _search_tavily(query: str, max_results: int, api_key: str) -> list[dict[str, str]]:
    """Tavily search API (https://tavily.com). Returns title/href/body dicts."""
    resp = httpx.post(
        "https://api.tavily.com/search",
        json={"api_key": api_key, "query": query, "max_results": max_results, "search_depth": "basic"},
        timeout=30,
    )
    resp.raise_for_status()
    out: list[dict[str, str]] = []
    for r in (resp.json().get("results") or [])[:max_results]:
        out.append({
            "title": (r.get("title") or "").strip(),
            "href": r.get("url") or "",
            "body": (r.get("content") or "").strip(),
        })
    return out


def _search_brave(query: str, max_results: int, api_key: str) -> list[dict[str, str]]:
    """Brave Search API. Returns title/href/body dicts."""
    resp = httpx.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": max_results},
        headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
        timeout=30,
    )
    resp.raise_for_status()
    results = ((resp.json().get("web") or {}).get("results")) or []
    out: list[dict[str, str]] = []
    for r in results[:max_results]:
        out.append({
            "title": (r.get("title") or "").strip(),
            "href": r.get("url") or "",
            "body": (r.get("description") or "").strip(),
        })
    return out


def _search_serpapi(query: str, max_results: int, api_key: str) -> list[dict[str, str]]:
    """SerpAPI (Google engine). Returns title/href/body dicts."""
    resp = httpx.get(
        "https://serpapi.com/search.json",
        params={"engine": "google", "q": query, "num": max_results, "api_key": api_key},
        timeout=30,
    )
    resp.raise_for_status()
    out: list[dict[str, str]] = []
    for r in (resp.json().get("organic_results") or [])[:max_results]:
        out.append({
            "title": (r.get("title") or "").strip(),
            "href": r.get("link") or "",
            "body": (r.get("snippet") or "").strip(),
        })
    return out


def _search(query: str, max_results: int) -> list[dict[str, str]]:
    """Search the web via the configured provider, falling back to keyless DuckDuckGo.

    A keyed provider (Tavily/Brave/SerpAPI) is used when selected and its key is set;
    if that call errors (bad key, rate limit, outage) we degrade to DuckDuckGo rather
    than failing the search. DuckDuckGo itself prefers the ddgs library, then HTML scrape.
    """
    prov = _SEARCH_CFG.get("provider", "duckduckgo")
    # Resolved at call time (not frozen at import) so the right provider fn is used.
    fn = {"tavily": _search_tavily, "brave": _search_brave, "serpapi": _search_serpapi}.get(prov)
    key = _SEARCH_CFG.get(prov, "")
    if fn and key:
        try:
            results = fn(query, max_results, key)
            if results:
                return results
        except Exception:
            pass  # keyed provider failed — degrade to DuckDuckGo below
    try:
        lib = _search_library(query, max_results)
        if lib:
            return lib
    except Exception:
        pass  # library hiccup (e.g. rate limit) — fall back to HTML scraping
    return _search_html(query, max_results)


# --- fetch ------------------------------------------------------------------

def _fetch_one(url: str, timeout: float = 30, max_chars: int | None = None) -> dict[str, str]:
    """Fetch one URL and return ``{url, text, error}`` (``error`` empty on success)."""
    try:
        resp = httpx.get(url, headers={"User-Agent": _UA}, follow_redirects=True, timeout=timeout)
        resp.raise_for_status()
    except Exception as exc:
        return {"url": url, "text": "", "error": f"{type(exc).__name__}: {exc}"}
    ctype = resp.headers.get("content-type", "")
    body = _html_to_text(resp.text) if "html" in ctype else resp.text
    if max_chars and len(body) > max_chars:
        body = body[:max_chars] + f"\n... [truncated to {max_chars} chars] ..."
    return {"url": url, "text": body, "error": ""}


# --- tool entry points ------------------------------------------------------

def _web_search(args: dict[str, Any], ctx: ToolContext) -> str:
    query = args["query"]
    max_results = int(args.get("max_results", 8))
    try:
        results = _search(query, max_results)
    except Exception as exc:
        return f"Error searching for {query!r}: {exc}"
    if not results:
        return f"No results found for {query!r}."
    lines: list[str] = []
    for r in results[:max_results]:
        line = f"- {r['title']}\n  {r['href']}"
        if r.get("body"):
            line += f"\n  {r['body']}"
        lines.append(line)
    return ctx.truncate(f"Search results for {query!r}:\n\n" + "\n".join(lines))


# How much text before a `find` match to include, so the model sees the heading and
# not just the middle of a sentence.
_FIND_LEAD = 200


def _web_fetch(args: dict[str, Any], ctx: ToolContext) -> str:
    """Fetch a URL as text, with a way to reach the part that was asked for.

    A long page used to come back truncated with no way to see the rest: asked to
    summarize one section of PEP 8, the model got the first 16k characters, which
    stopped short of it, and fell back to three `curl | python3 -c` pipelines — three
    permission prompts, in ask mode, for a read-only summary. `find` jumps to a
    heading and `start_char` pages through, so the whole document is reachable
    through the tool.
    """
    url = args["url"]
    res = _fetch_one(url)  # fetch whole, slice below: the tail must stay reachable
    if res["error"]:
        return f"Error fetching {url}: {res['error']}"
    text = res["text"] or ""
    total = len(text)
    raw_max = args.get("max_chars")
    limit = max(500, int(raw_max) if raw_max else ctx.config.max_output_chars)

    start = max(0, int(args.get("start_char") or 0))
    note = ""
    needle = (args.get("find") or "").strip()
    if needle:
        at = text.lower().find(needle.lower(), start)
        if at == -1:
            note = f"\n[{needle!r} does not appear in this page — showing from char {start}.]"
        else:
            start = max(0, at - _FIND_LEAD)
    if start >= total and total:
        return (
            f"URL: {url}\n\nError: start_char {start} is past the end of this page "
            f"({total} chars). Use a start_char between 0 and {total}."
        )

    body = text[start:start + limit]
    end = start + len(body)
    header = f"URL: {url}"
    if start or end < total:
        header += f"\n[chars {start}-{end} of {total}]"
    footer = ""
    if end < total:
        footer = (
            f"\n\n[{total - end} chars not shown. Call web_fetch again with "
            f"start_char={end} for the next part, or find=\"<text>\" to jump "
            "straight to a section.]"
        )
    return f"{header}{note}\n\n{body}{footer}"


_PLAYWRIGHT_HINT = (
    "Error: browser_fetch needs Playwright + a browser, which aren't installed. Install with:\n"
    "  pip install playwright && python -m playwright install chromium\n"
    "Until then use web_fetch (it can't run JavaScript, so JS-rendered pages may be empty)."
)


def _browser_fetch(args: dict[str, Any], ctx: ToolContext) -> str:
    """Render a page in headless Chromium (runs its JavaScript) and return text."""
    url = args["url"]
    raw_max = args.get("max_chars")
    max_chars = int(raw_max) if raw_max else None
    timeout = int(args.get("timeout", 30))
    wait_selector = (args.get("wait_selector") or "").strip()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return _PLAYWRIGHT_HINT

    title = ""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_page(user_agent=_UA)
                page.set_default_timeout(timeout * 1000)
                page.goto(url, wait_until="domcontentloaded")
                # Give JS a chance to populate the page: wait for an explicit selector
                # if given, else until the network settles (best-effort, non-fatal).
                if wait_selector:
                    try:
                        page.wait_for_selector(wait_selector)
                    except Exception:
                        pass
                else:
                    try:
                        page.wait_for_load_state("networkidle", timeout=min(timeout, 8) * 1000)
                    except Exception:
                        pass
                text = page.inner_text("body")
                title = page.title()
            finally:
                browser.close()
    except Exception as exc:
        return (
            f"Error rendering {url} with browser_fetch: {type(exc).__name__}: {exc}\n"
            "(If a browser isn't installed, run: python -m playwright install chromium)"
        )

    text = re.sub(r"\n{3,}", "\n\n", text or "").strip()
    if max_chars and len(text) > max_chars:
        text = text[:max_chars] + f"\n... [truncated to {max_chars} chars] ..."
    header = f"URL: {url}" + (f"\nTitle: {title}" if title else "")
    return ctx.truncate(f"{header}\n\n{text}" if text else f"{header}\n\n(no readable text after rendering)")


def _deep_research(args: dict[str, Any], ctx: ToolContext) -> str:
    query = (args.get("query") or "").strip()
    if not query:
        return "Error: 'query' is required."
    subs = args.get("subqueries")
    subqueries = [str(s).strip() for s in subs if str(s).strip()] if isinstance(subs, list) else []
    queries = [query] + subqueries

    results_per_query = int(args.get("results_per_query", 5))
    max_pages = int(args.get("max_pages", 5))
    per_source_chars = int(args.get("per_source_chars", 2000))

    # 1) Search every query and collect unique URLs (order preserved).
    seen: set[str] = set()
    sources: list[dict[str, str]] = []
    search_errors: list[str] = []
    for q in queries:
        try:
            for r in _search(q, results_per_query):
                href = r.get("href")
                if not href or href in seen:
                    continue
                seen.add(href)
                sources.append({**r, "query": q})
        except Exception as exc:
            search_errors.append(f"{q!r}: {exc}")

    if not sources:
        msg = f"No search results for: {', '.join(repr(q) for q in queries)}."
        if search_errors:
            msg += " Errors: " + "; ".join(search_errors)
        return msg

    to_fetch = sources[:max_pages]
    ctx.console.print(
        f"[cyan]deep_research:[/cyan] {len(queries)} queries → {len(sources)} unique "
        f"sources, fetching top {len(to_fetch)}…"
    )

    # 2) Fetch the top pages concurrently.
    fetched: dict[int, dict[str, str]] = {}

    def _work(pair: tuple[int, dict[str, str]]) -> tuple[int, dict[str, str]]:
        idx, src = pair
        return idx, _fetch_one(src["href"], timeout=20, max_chars=per_source_chars)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(to_fetch))) as pool:
        for idx, res in pool.map(_work, list(enumerate(to_fetch))):
            fetched[idx] = res

    # 3) Assemble a source-tagged digest for the model to synthesize from.
    citations: list[str] = []
    blocks: list[str] = []
    for idx, src in enumerate(to_fetch):
        n = idx + 1
        res = fetched.get(idx, {"text": "", "error": "not fetched"})
        citations.append(f"[{n}] {src['title'] or src['href']} — {src['href']}")
        header = f"=== Source [{n}] {src['title']}\nURL: {src['href']}"
        if src.get("body"):
            header += f"\nSearch snippet: {src['body']}"
        body = f"(could not fetch: {res['error']})" if res["error"] else (res["text"] or "(empty page)")
        blocks.append(f"{header}\n\n{body}")

    digest = (
        f"Deep research digest for: {query}\n"
        f"Queries run: {', '.join(repr(q) for q in queries)}\n"
        f"Fetched {len(to_fetch)} of {len(sources)} unique sources.\n\n"
        "SOURCES:\n" + "\n".join(citations) + "\n\n"
        + "\n\n".join(blocks)
        + "\n\nNow synthesize an answer to the original question using the sources "
        "above. Cite sources inline as [n], cross-check key claims across at least "
        "two sources where possible, and end with a numbered Sources list."
    )
    if search_errors:
        digest += "\n\n(Note: some searches failed: " + "; ".join(search_errors) + ")"
    return ctx.truncate(digest)


TOOLS = [
    Tool(
        name="web_search",
        description=(
            "Search the web and return a list of results (title, URL, and a short "
            "snippet when available). Use it FIRST for anything that may have changed "
            "since your training data: current AI models, package versions, prices, "
            "news. Follow up with web_fetch to read a result, or use deep_research to "
            "search-and-read several sources at once."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "description": "Default 8."},
            },
            "required": ["query"],
        },
        run=_web_search,
    ),
    Tool(
        name="web_fetch",
        description=(
            "Fetch a URL and return its readable text content (HTML is stripped to text). "
            "Long pages come back in parts: use find to jump to a section by its heading "
            "or wording, and start_char (from the note at the end of the output) to read on. "
            "Fast, but does NOT run JavaScript — if the page comes back near-empty or is an "
            "interactive search tool / single-page app, retry with browser_fetch."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "find": {
                    "type": "string",
                    "description": (
                        "Show the page from the first occurrence of this text (case-"
                        "insensitive) — the way to reach one section of a long document."
                    ),
                },
                "start_char": {
                    "type": "integer",
                    "description": "Start this many characters into the page. Default 0.",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Optional cap on returned characters for this page.",
                },
            },
            "required": ["url"],
        },
        run=_web_fetch,
    ),
    Tool(
        name="browser_fetch",
        description=(
            "Fetch a URL by rendering it in a headless browser that RUNS the page's "
            "JavaScript, then return the visible text. Use for pages web_fetch can't read: "
            "JS-driven directory/search tools, dynamic listings, single-page apps. Slower "
            "than web_fetch, so prefer web_fetch first and escalate to this when needed. "
            "Pass wait_selector to wait for a specific element before reading."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "wait_selector": {
                    "type": "string",
                    "description": "Optional CSS selector to wait for before reading (e.g. results loaded).",
                },
                "timeout": {"type": "integer", "description": "Seconds to wait for load (default 30)."},
                "max_chars": {"type": "integer", "description": "Optional cap on returned characters."},
            },
            "required": ["url"],
        },
        run=_browser_fetch,
    ),
    Tool(
        name="deep_research",
        description=(
            "Research a question in one call: searches the web for the query (plus any "
            "sub-queries you supply), de-duplicates the hits, fetches the top pages, and "
            "returns a source-tagged digest with excerpts ready to synthesize and cite. "
            "Use this instead of chaining many web_search/web_fetch calls. For broad "
            "topics, pass 3-5 focused sub-queries covering different angles."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The main research question."},
                "subqueries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional focused sub-queries covering different angles.",
                },
                "results_per_query": {"type": "integer", "description": "Search hits per query (default 5)."},
                "max_pages": {"type": "integer", "description": "Total pages to fetch (default 5)."},
                "per_source_chars": {"type": "integer", "description": "Char budget per fetched page (default 2000)."},
            },
            "required": ["query"],
        },
        run=_deep_research,
    ),
]
