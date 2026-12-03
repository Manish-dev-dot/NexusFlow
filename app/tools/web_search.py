"""Asynchronous DuckDuckGo search and page text extraction with graceful fallbacks."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import httpx
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_SEARCH_SEMAPHORE = asyncio.Semaphore(1)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class SearchPageResult(BaseModel):
    """Normalized search result with extracted page text or snippet fallback."""

    title: str = Field(default="")
    url: str = Field(default="")
    snippet: str = Field(default="")
    content: str = Field(default="")
    fetch_status: str = Field(default="ok")


def _clean_html_text(html: str, max_chars: int = 4000) -> str:
    """Strip non-content tags and normalize whitespace from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav", "aside"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


def _ddg_search_sync(query: str, max_results: int) -> list[dict[str, Any]]:
    """Run synchronous DuckDuckGo text search using reliable backends with query shortening fallback."""
    queries_to_try = [query]
    words = query.split()
    if len(words) > 7:
        queries_to_try.append(" ".join(words[:7]))

    for candidate_query in queries_to_try:
        for backend in ("lite", "auto", "html"):
            try:
                with DDGS() as ddgs:
                    results = list(ddgs.text(candidate_query, max_results=max_results, backend=backend))
                if results:
                    return results
            except Exception as exc:
                logger.debug("DDGS backend=%s failed for '%s': %s", backend, candidate_query, exc)
    return []


async def _fetch_page_text(
    client: httpx.AsyncClient,
    url: str,
    snippet: str,
    max_chars: int = 4000,
) -> tuple[str, str]:
    """Fetch a web page and extract clean text, falling back to snippet on failure."""
    if not url or not url.startswith(("http://", "https://")):
        return snippet, "fallback_invalid_url"

    try:
        response = await client.get(url, follow_redirects=True)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
            if "text/plain" in content_type:
                text = re.sub(r"\s+", " ", response.text).strip()[:max_chars]
                return (text or snippet), "ok_plain_text"
            return snippet, f"fallback_unsupported_type:{content_type}"

        cleaned = _clean_html_text(response.text, max_chars=max_chars)
        if len(cleaned) < 80:
            return (snippet or cleaned), "fallback_thin_content"
        return cleaned, "ok"
    except httpx.HTTPStatusError as exc:
        logger.debug("HTTP %s fetching %s; using snippet fallback", exc.response.status_code, url)
        return snippet, f"fallback_http_{exc.response.status_code}"
    except Exception as exc:
        logger.debug("Error fetching %s (%s); using snippet fallback", url, exc)
        return snippet, "fallback_request_error"


async def search_and_fetch(
    query: str,
    max_results: int = 4,
    fetch_timeout_seconds: float = 8.0,
    max_chars_per_page: int = 4000,
) -> list[SearchPageResult]:
    """Query DuckDuckGo asynchronously and enrich top results with cleaned page text."""
    try:
        async with _SEARCH_SEMAPHORE:
            raw_results = await asyncio.to_thread(_ddg_search_sync, query, max_results)
            await asyncio.sleep(0.25)
    except Exception as exc:
        logger.warning("DuckDuckGo search failed for '%s': %s", query, exc)
        return []

    if not raw_results:
        return []

    limits = httpx.Limits(max_connections=max_results, max_keepalive_connections=max_results)
    async with httpx.AsyncClient(
        headers=DEFAULT_HEADERS,
        timeout=httpx.Timeout(fetch_timeout_seconds),
        limits=limits,
    ) as client:
        tasks = []
        normalized: list[tuple[str, str, str]] = []
        for item in raw_results:
            title = str(item.get("title") or "").strip()
            url = str(item.get("href") or item.get("link") or "").strip()
            snippet = str(item.get("body") or item.get("snippet") or "").strip()
            normalized.append((title, url, snippet))
            tasks.append(_fetch_page_text(client, url, snippet, max_chars=max_chars_per_page))

        fetched = await asyncio.gather(*tasks, return_exceptions=True)

    results: list[SearchPageResult] = []
    for (title, url, snippet), fetch_outcome in zip(normalized, fetched):
        if isinstance(fetch_outcome, Exception):
            content, status = snippet, "fallback_exception"
        else:
            content, status = fetch_outcome
        results.append(
            SearchPageResult(
                title=title,
                url=url,
                snippet=snippet,
                content=content,
                fetch_status=status,
            )
        )
    return results
