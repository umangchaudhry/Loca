"""Web tools: fetch a URL as text, and a keyless web search via DuckDuckGo.

These reach out to the network even though the model runs locally. Disable them
by setting ``enable_web = false`` in loca.toml. For higher-quality search,
swap ``_web_search`` for a provider with an API key (Brave, Tavily, SerpAPI...).
"""

from __future__ import annotations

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


def _web_fetch(args: dict[str, Any], ctx: ToolContext) -> str:
    url = args["url"]
    try:
        resp = httpx.get(url, headers={"User-Agent": _UA}, follow_redirects=True, timeout=30)
        resp.raise_for_status()
    except Exception as exc:
        return f"Error fetching {url}: {exc}"
    ctype = resp.headers.get("content-type", "")
    body = _html_to_text(resp.text) if "html" in ctype else resp.text
    return ctx.truncate(f"URL: {url}\n\n{body}")


def _web_search(args: dict[str, Any], ctx: ToolContext) -> str:
    query = args["query"]
    url = "https://duckduckgo.com/html/?q=" + urllib.parse.quote(query)
    try:
        resp = httpx.get(url, headers={"User-Agent": _UA}, follow_redirects=True, timeout=30)
        resp.raise_for_status()
    except Exception as exc:
        return f"Error searching for {query!r}: {exc}"

    results: list[str] = []
    pattern = re.compile(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
    for href, title in pattern.findall(resp.text):
        title_text = re.sub(r"<[^>]+>", "", title).strip()
        # DuckDuckGo wraps the real URL in a redirect; unwrap if present.
        m = re.search(r"uddg=([^&]+)", href)
        link = urllib.parse.unquote(m.group(1)) if m else href
        results.append(f"- {title_text}\n  {link}")
        if len(results) >= int(args.get("max_results", 8)):
            break
    if not results:
        return f"No results found for {query!r} (or DuckDuckGo changed its markup)."
    return ctx.truncate(f"Search results for {query!r}:\n\n" + "\n".join(results))


TOOLS = [
    Tool(
        name="web_fetch",
        description="Fetch a URL and return its readable text content (HTML is stripped to text).",
        parameters={
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
        run=_web_fetch,
    ),
    Tool(
        name="web_search",
        description="Search the web (via DuckDuckGo) and return a list of titles and URLs. Follow up with web_fetch to read a result.",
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
]
