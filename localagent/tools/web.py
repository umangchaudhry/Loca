"""Web tools: search, fetch a URL as text, and a deep-research aggregator.

These reach out to the network even though the model runs locally. Disable them
all by setting ``enable_web = false`` in loca.toml.

Search prefers the ``ddgs`` library (maintained successor to
``duckduckgo_search``) for robust results with snippets, and falls back to
scraping DuckDuckGo's HTML endpoint when the library isn't installed or errors.
For higher-quality search, swap ``_search`` for a provider with an API key
(Brave, Tavily, SerpAPI...).
"""

from __future__ import annotations

import concurrent.futures
import re
import urllib.parse
from typing import Any

import httpx

from .base import Tool, ToolContext

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) loca-agent/0.1"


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


def _search(query: str, max_results: int) -> list[dict[str, str]]:
    """Search the web: prefer the library (snippets, robust), else HTML scrape."""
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


def _web_fetch(args: dict[str, Any], ctx: ToolContext) -> str:
    url = args["url"]
    raw_max = args.get("max_chars")
    res = _fetch_one(url, max_chars=int(raw_max) if raw_max else None)
    if res["error"]:
        return f"Error fetching {url}: {res['error']}"
    return ctx.truncate(f"URL: {url}\n\n{res['text']}")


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
            "snippet when available). Follow up with web_fetch to read a result, or "
            "use deep_research to search-and-read several sources at once."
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
        description="Fetch a URL and return its readable text content (HTML is stripped to text).",
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string"},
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
