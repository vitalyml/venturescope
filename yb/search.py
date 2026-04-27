from __future__ import annotations

import logging
import os
from typing import Any

from langchain_tavily import TavilySearch

from .config import get_settings
from .schema import SearchHit, SearchResult

log = logging.getLogger(__name__)

# Minimal heuristic — Tavily wants lowercase plain English country names.
_COUNTRY_HINTS: dict[str, str] = {
    "russia": "russia",
    "moscow": "russia",
    "spb": "russia",
    "saint petersburg": "russia",
    "usa": "united states",
    "united states": "united states",
    "uk": "united kingdom",
    "united kingdom": "united kingdom",
    "germany": "germany",
    "france": "france",
    "spain": "spain",
    "italy": "italy",
    "poland": "poland",
    "kazakhstan": "kazakhstan",
    "ukraine": "ukraine",
}


def _infer_country(location: str) -> str | None:
    loc = location.lower()
    for needle, country in _COUNTRY_HINTS.items():
        if needle in loc:
            return country
    return None


def _build_tool(
    *,
    max_results: int,
    time_range: str | None,
    topic: str,
    search_depth: str,
    country: str | None,
) -> TavilySearch:
    kwargs: dict[str, Any] = {
        "max_results": max_results,
        "topic": topic,
        "search_depth": search_depth,
        "include_answer": False,
    }
    if time_range:
        kwargs["time_range"] = time_range
    if country and topic == "general":
        kwargs["country"] = country
    return TavilySearch(**kwargs)


def web_search(
    query: str,
    *,
    location: str | None = None,
    time_range: str | None = None,
    topic: str = "general",
    max_results: int | None = None,
) -> SearchResult:
    """Run Tavily with date-aware defaults and return a structured SearchResult."""
    settings = get_settings()

    if "TAVILY_API_KEY" not in os.environ:
        os.environ["TAVILY_API_KEY"] = settings.tavily_api_key.get_secret_value()

    effective_time_range = time_range or settings.tavily_default_time_range
    effective_max = max_results or settings.tavily_max_results
    country = _infer_country(location) if location else None

    log.info(
        "tavily query=%r time_range=%s country=%s max_results=%d",
        query,
        effective_time_range,
        country,
        effective_max,
    )

    tool = _build_tool(
        max_results=effective_max,
        time_range=effective_time_range,
        topic=topic,
        search_depth=settings.tavily_search_depth,
        country=country,
    )

    raw = tool.invoke({"query": query})
    hits: list[SearchHit] = []
    for r in raw.get("results", []) or []:
        hits.append(
            SearchHit(
                title=r.get("title", "") or "",
                url=r.get("url", "") or "",
                content=(r.get("content") or "")[:1000],
                published_date=r.get("published_date"),
                score=r.get("score"),
            )
        )
    return SearchResult(query=query, time_range=effective_time_range, hits=hits)
