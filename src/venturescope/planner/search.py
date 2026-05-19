"""Web search backends for the planner.

Architecture:

- ``SerpProvider`` is the SERP-fetch contract (query → list of hit metadata).
  Two implementations: ``BingLightpandaSerp`` (free, uses lightpanda; Bing's
  anti-bot ranker often serves decoy results) and ``BraveSerp`` (Brave Search
  API; needs ``BRAVE_SEARCH_API_KEY``).
- ``LightpandaSearch`` composes a ``SerpProvider`` with lightpanda page
  rendering — for each SERP hit it fetches the result page as markdown so the
  observer LLM has full content, not just a snippet.
- ``SearchProtocol`` is what the planner sees; ``NoopSearch`` is the fallback
  when the binary is missing or the configured backend is unusable.
"""

from __future__ import annotations

import base64
import binascii
import html
import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from venturescope.llm.client import LLMClient

from .config import get_planner_settings
from .lightpanda import (
    LightpandaError,
    LightpandaNotInstalledError,
    LightpandaTimeoutError,
    fetch,
)
from .schema import SearchHit, SearchResult

log = logging.getLogger(__name__)

_BING_SEARCH_URL = "https://www.bing.com/search"
_BING_REDIRECT_HOSTS = {"www.bing.com", "bing.com", "cn.bing.com"}
_BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
_SERPER_ENDPOINT = "https://google.serper.dev/search"
_FIRECRAWL_ENDPOINT = "https://api.firecrawl.dev/v2/search"
ADK_SYNTHESIS_URL = "https://gemini.google.com/"
_PER_HIT_CONTENT_CHARS = 8_000

_RESULT_BLOCK_RE = re.compile(
    r'<li[^>]*class="[^"]*\bb_algo\b[^"]*"[^>]*>(?P<body>.*?)</li>',
    flags=re.DOTALL,
)
_TITLE_ANCHOR_RE = re.compile(
    r'<h2[^>]*>.*?<a[^>]*href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>',
    flags=re.DOTALL,
)
_SNIPPET_RE = re.compile(r"<p[^>]*>(?P<snippet>.*?)</p>", flags=re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True, slots=True)
class SerpHit:
    """SERP-only metadata before per-page rendering."""

    title: str
    url: str
    snippet: str


class SerpProviderError(RuntimeError):
    pass


class BraveAuthError(SerpProviderError):
    pass


class SerperAuthError(SerpProviderError):
    pass


class FirecrawlAuthError(SerpProviderError):
    pass


class SerpProvider(Protocol):
    def serp(self, query: str, *, top_k: int, location: str | None = None) -> list[SerpHit]: ...


class SearchProtocol(Protocol):
    def search(self, query: str, *, location: str | None = None) -> SearchResult: ...


# Gemini grounding redirect URLs are opaque token strings (host
# ``vertexaisearch.cloud.google.com``). The actual destination domain is
# carried in the ``title`` field as a bare hostname like ``caffico.rs``.
# Storing the redirect as the hit ``url`` makes downstream observers see
# every ADK source as the same domain (low confidence). Prefer the title
# as a synthetic ``https://<domain>/`` URL when it looks like a hostname.
_OPAQUE_REDIRECT_HOST = "vertexaisearch.cloud.google.com"
_HOSTNAME_LIKE_RE = re.compile(
    r"^[a-z0-9]([a-z0-9\-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9\-]*[a-z0-9])?)+$"
)


def _resolve_grounding_hit_url(url: str, title: str) -> str:
    """Return a user-friendly URL for a grounding hit.

    If ``url`` is a Vertex grounding-redirect token but ``title`` is a bare
    hostname (Gemini's convention for grounding sources), return
    ``https://<title>/`` so observers attribute the evidence to the real
    domain. Otherwise return ``url`` unchanged.
    """
    if not url or _OPAQUE_REDIRECT_HOST not in url:
        return url
    candidate = (title or "").strip().lower()
    if candidate and _HOSTNAME_LIKE_RE.match(candidate):
        return f"https://{candidate}/"
    return url


# Prefixes that signal a hit's extracted content is anti-info — the URL
# context tool politely apologising rather than returning real data. Without
# filtering, these hits travel into the observer LLM as "evidence" and waste
# context (and occasionally confuse the model). The same set is used by
# ``planner.agent._fetch_u_plus_ref_benchmark``; keeping a local copy here
# avoids the circular import.
_HIT_ANTI_INFO_PREFIXES: tuple[str, ...] = (
    "i am unable",
    "i cannot",
    "i could not",
    "i was unable",
    "i apologize",
    "i'm sorry",
    "sorry, ",
    "the provided url",
    "the url provided",
    "the provided article",
    "the article provided",
    "the provided link",
    "specific data",
    "while specific data",
    "no specific data",
    "no data was found",
    "data is not available",
    "information is not available",
    "the page is behind a paywall",
)


def _is_hit_anti_info(content: str) -> bool:
    """True when the hit content starts with an apology / not-available marker."""
    head = (content or "").strip().lower()[:120]
    return any(head.startswith(prefix) for prefix in _HIT_ANTI_INFO_PREFIXES)


def _filter_anti_info_hits(hits: list[SearchHit]) -> list[SearchHit]:
    """Drop hits whose content is anti-info / apology rather than real data.

    The synthesis hit (url=ADK_SYNTHESIS_URL) is preserved even if its content
    starts with an apology — the synthesis blob may still summarize useful
    detail further down. Only per-source hits are aggressively filtered.
    """
    out: list[SearchHit] = []
    for hit in hits:
        if hit.url == ADK_SYNTHESIS_URL:
            out.append(hit)
            continue
        if _is_hit_anti_info(hit.content):
            log.info(
                "search anti-info hit dropped: %s (%s...)"  # noqa: UP031
                % (hit.url, hit.content[:60])
            )
            continue
        out.append(hit)
    return out


def _promote_synthesis_url(hits: list[SearchHit], grounding_urls: list[str]) -> list[SearchHit]:
    """Replace the synthesis hit's placeholder URL with a real grounding URL.

    By default Gemini grounded search returns a synthesis blob attributed to
    ``https://gemini.google.com/``. Downstream observers atribut evidence to
    that placeholder, so all extracted facts end up with the same generic
    "source". When a real grounding URL is available (after the
    ``_resolve_grounding_hit_url`` pass), swap it in so confidence/auditing
    sees a real domain. The synthesis content is preserved unchanged.
    """
    if not hits or not grounding_urls:
        return hits
    first_real = next(
        (url for url in grounding_urls if url and ADK_SYNTHESIS_URL not in url),
        None,
    )
    if not first_real:
        return hits
    updated: list[SearchHit] = []
    for hit in hits:
        if hit.url == ADK_SYNTHESIS_URL:
            updated.append(
                SearchHit(
                    title=hit.title,
                    url=first_real,
                    content=hit.content,
                    published_date=hit.published_date,
                    score=hit.score,
                )
            )
        else:
            updated.append(hit)
    return updated


class NoopSearch:
    def search(self, query: str, *, location: str | None = None) -> SearchResult:
        raise NotImplementedError("search not configured")


class BingLightpandaSerp:
    """Bing HTML SERP via lightpanda. Free, but Bing's anti-bot ranker often
    serves decoy results to anonymous browsers — quality is unreliable."""

    def serp(self, query: str, *, top_k: int, location: str | None = None) -> list[SerpHit]:
        url = self._bing_url(query)
        try:
            serp_html = fetch(url, dump="html", strip_mode="full")
        except LightpandaNotInstalledError:
            raise
        except (LightpandaTimeoutError, LightpandaError) as exc:
            log.warning("SERP fetch failed for %r: %s" % (query, exc))  # noqa: UP031
            return []
        return _parse_bing_serp(serp_html, limit=top_k)

    @staticmethod
    def _bing_url(query: str) -> str:
        params = {
            "q": query,
            "setlang": "en",
            "cc": "us",
            "mkt": "en-US",
            "count": "15",
        }
        return f"{_BING_SEARCH_URL}?{urllib.parse.urlencode(params)}"


class BraveSerp:
    """Brave Search API SERP. Requires ``BRAVE_SEARCH_API_KEY`` env var.

    Free tier: 2000 queries/month at api-dashboard.search.brave.com.
    """

    def __init__(self, *, api_key: str | None = None, request_timeout_s: float = 8.0) -> None:
        key = api_key if api_key is not None else os.getenv("BRAVE_SEARCH_API_KEY")
        if not key:
            raise BraveAuthError(
                "BRAVE_SEARCH_API_KEY is required for the Brave search backend; "
                "grab a free key from https://api-dashboard.search.brave.com"
            )
        self._api_key = key
        self._timeout = request_timeout_s

    def serp(self, query: str, *, top_k: int, location: str | None = None) -> list[SerpHit]:
        params = {
            "q": query,
            "count": str(min(top_k, 20)),
            "search_lang": "en",
            "country": "us",
            "safesearch": "moderate",
        }
        url = f"{_BRAVE_ENDPOINT}?{urllib.parse.urlencode(params)}"
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                "X-Subscription-Token": self._api_key,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise BraveAuthError(f"Brave API rejected key: HTTP {exc.code}") from exc
            log.warning("Brave SERP HTTP %s for %r" % (exc.code, query))  # noqa: UP031
            return []
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            log.warning("Brave SERP failed for %r: %s" % (query, exc))  # noqa: UP031
            return []

        results = payload.get("web", {}).get("results", [])
        hits: list[SerpHit] = []
        for r in results[:top_k]:
            url = r.get("url")
            title = _strip_html(r.get("title") or "")
            snippet = _strip_html(r.get("description") or "")
            if not (url and title):
                continue
            hits.append(SerpHit(title=title, url=url, snippet=snippet))
        return hits


class SerperSerp:
    """Serper.dev Google SERP. Requires ``SERPER_API_KEY`` env var.

    Free tier: 2,500 queries/month at serper.dev (no credit card). Returns real
    Google organic results — wider URL coverage than Brave or Bing-anonymous.
    """

    def __init__(self, *, api_key: str | None = None, request_timeout_s: float = 8.0) -> None:
        key = api_key if api_key is not None else os.getenv("SERPER_API_KEY")
        if not key:
            raise SerperAuthError(
                "SERPER_API_KEY is required for the Serper search backend; "
                "grab a free key (2500 q/month) from https://serper.dev"
            )
        self._api_key = key
        self._timeout = request_timeout_s

    def serp(self, query: str, *, top_k: int, location: str | None = None) -> list[SerpHit]:
        # Geo/language signals:
        #   gl/hl    → Google ranking hints (soft)
        #   location → Serper's datacenter location, the primary geo signal
        # Avoid Google's `cr` (country restrict) — it preferentially keeps mega-
        # domains (microsoft.com, apple.com, dictionaries) and drops niche
        # domains (.design TLDs, small SaaS agencies), making results worse.
        params: dict[str, object] = {
            "q": query,
            "num": min(top_k, 20),
            "gl": "us",
            "hl": "en",
        }
        if location:
            params["location"] = _canonical_location(location)
        body = json.dumps(params).encode("utf-8")
        request = urllib.request.Request(
            _SERPER_ENDPOINT,
            data=body,
            headers={
                "X-API-KEY": self._api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise SerperAuthError(f"Serper API rejected key: HTTP {exc.code}") from exc
            log.warning("Serper SERP HTTP %s for %r" % (exc.code, query))  # noqa: UP031
            return []
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            log.warning("Serper SERP failed for %r: %s" % (query, exc))  # noqa: UP031
            return []

        results = payload.get("organic", [])
        hits: list[SerpHit] = []
        for r in results[:top_k]:
            url = r.get("link")
            title = _strip_html(r.get("title") or "")
            snippet = _strip_html(r.get("snippet") or "")
            if not (url and title):
                continue
            hits.append(SerpHit(title=title, url=url, snippet=snippet))
        return hits


class FirecrawlSearch:
    """Firecrawl ``/v2/search`` — SERP + clean LLM-ready content in one call.

    Replaces the SerpProvider+lightpanda pipeline for backends that bundle
    rendering. Firecrawl is purpose-built for content extraction and produces
    cleaner markdown than lightpanda's full-page dump.

    Free tier: 1000 credits/month. Cost ≈ ``ceil(top_k / 10) * 2 + top_k``
    credits per search step (search + per-result scrape).
    """

    def __init__(self, *, api_key: str | None = None, request_timeout_s: float = 30.0) -> None:
        key = api_key if api_key is not None else os.getenv("FIRECRAWL_API_KEY")
        if not key:
            raise FirecrawlAuthError(
                "FIRECRAWL_API_KEY is required for the Firecrawl search backend; "
                "grab a free key (1000 credits/month) from https://www.firecrawl.dev"
            )
        self._api_key = key
        self._timeout = request_timeout_s
        settings = get_planner_settings()
        self._top_k = settings.search_top_k

    def search(self, query: str, *, location: str | None = None) -> SearchResult:
        body_payload: dict[str, object] = {
            "query": query,
            "limit": self._top_k,
            "country": "US",
            "scrapeOptions": {"formats": [{"type": "markdown"}]},
        }
        if location:
            body_payload["location"] = _canonical_location(location)
        body = json.dumps(body_payload).encode("utf-8")
        request = urllib.request.Request(
            _FIRECRAWL_ENDPOINT,
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise FirecrawlAuthError(f"Firecrawl rejected key: HTTP {exc.code}") from exc
            log.warning("Firecrawl HTTP %s for %r" % (exc.code, query))  # noqa: UP031
            return SearchResult(query=query, hits=[])
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            log.warning("Firecrawl call failed for %r: %s" % (query, exc))  # noqa: UP031
            return SearchResult(query=query, hits=[])

        web_results = payload.get("data", {}).get("web", [])
        credits = payload.get("creditsUsed")
        if credits is not None:
            log.info("Firecrawl: %d credits used for %r" % (credits, query))  # noqa: UP031

        hits: list[SearchHit] = []
        for r in web_results[: self._top_k]:
            url = r.get("url")
            title = _strip_html(r.get("title") or "")
            description = _strip_html(r.get("description") or "")
            markdown = (r.get("markdown") or "").strip()
            if not (url and title):
                continue
            content = _compose_content(snippet=description, page_markdown=markdown)
            hits.append(
                SearchHit(
                    title=title,
                    url=url,
                    content=content[:_PER_HIT_CONTENT_CHARS],
                )
            )
        _log_hits(query, hits)
        return SearchResult(query=query, hits=hits)


def _build_gemini_search_llm(model: str, api_keys: list[str] | None) -> LLMClient:
    """Construct a Gemini-backed :class:`LLMClient` wrapped for invocation logging.

    Imports are lazy so importing :mod:`venturescope.planner.search` does not
    require ``google-genai`` on systems where the Gemini backend is unused.
    Propagates :class:`GeminiUnavailableError` so the planner factory can fall
    back to :class:`NoopSearch`.
    """
    from venturescope.config import get_settings
    from venturescope.llm.gemini_client import GeminiClient
    from venturescope.llm.logging_decorator import LoggingLLMClient

    inner = GeminiClient(model=model, api_keys=api_keys)
    settings = get_settings()
    return LoggingLLMClient(inner, max_payload_chars=settings.llm_log_max_payload_chars)


class GeminiBackedSearch:
    """Gemini grounded search backend mediated by :class:`LLMClient`.

    The backend issues one grounded web-search call via the injected
    :class:`LLMClient` and, when ``crawl`` is enabled, follows up with
    per-URL extraction calls. All retry/key-rotation logic lives in the
    underlying :class:`~venturescope.llm.gemini_client.GeminiClient`; this
    class is intentionally a thin orchestrator that mirrors the legacy
    post-processing pipeline (anti-info filter → grounding URL dedupe →
    synthesis-URL promotion).
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        crawl: bool = False,
        top_k: int | None = None,
    ) -> None:
        self._llm = llm
        self._crawl = crawl
        self._top_k = top_k if top_k is not None else get_planner_settings().search_top_k

    @property
    def crawl(self) -> bool:
        return self._crawl

    def search(self, query: str, *, location: str | None = None) -> SearchResult:
        try:
            grounded = self._llm.grounded_web_search(query, location=location)
        except Exception as exc:
            log.warning(
                "GeminiBackedSearch grounded_web_search failed: %s",
                type(exc).__name__,
            )
            return SearchResult(query=query, hits=[])

        # Resolve + dedupe grounding URLs BEFORE constructing hits or crawling
        # so a duplicate-heavy grounded result does not produce duplicate hits
        # or duplicate extraction calls.
        resolved_urls: list[tuple[str, str]] = []
        seen: set[str] = set()
        for grounding_url in grounded.grounding_urls:
            raw_url = (grounding_url.url or "").strip()
            if not raw_url:
                continue
            title = (grounding_url.title or "").strip() or raw_url
            resolved_url = _resolve_grounding_hit_url(raw_url, grounding_url.title or "")
            if resolved_url in seen:
                continue
            seen.add(resolved_url)
            resolved_urls.append((resolved_url, title))

        grounding_urls = _dedupe_grounding_urls([url for url, _ in resolved_urls])

        # Empty grounded result short-circuit: no synthesis placeholder hit.
        if not resolved_urls:
            return SearchResult(query=query, hits=[], grounding_urls=grounding_urls)

        synthesis_text = (grounded.text or "").strip()
        synthesis_content = _compose_content(snippet=synthesis_text, page_markdown="")[
            :_PER_HIT_CONTENT_CHARS
        ]

        hits: list[SearchHit] = [
            SearchHit(
                title="ADK synthesis",
                url=ADK_SYNTHESIS_URL,
                content=synthesis_content,
            )
        ]
        for resolved_url, title in resolved_urls:
            hits.append(
                SearchHit(
                    title=title,
                    url=resolved_url,
                    content=synthesis_content,
                )
            )

        if self._crawl:
            top_hits = [h for h in hits if h.url != ADK_SYNTHESIS_URL][: self._top_k]
            for hit in top_hits:
                # Per-URL extraction failures (most commonly 429 quota after the
                # grounded_web_search call succeeded) MUST NOT abort the whole
                # search — keep the synthesis hit + any already-extracted hits.
                try:
                    extracted = self._llm.extract_url_content(hit.url, query=query)
                except Exception as exc:  # noqa: BLE001
                    log.warning(
                        "GeminiBackedSearch extract_url_content failed for %s: %s",
                        hit.url,
                        type(exc).__name__,
                    )
                    continue
                content = (extracted.text or "").strip()
                if not content:
                    log.warning(
                        "GeminiBackedSearch extract_url_content empty for %s",
                        hit.url,
                    )
                    continue
                index = hits.index(hit)
                hits[index] = SearchHit(
                    title=hit.title,
                    url=hit.url,
                    content=content[:_PER_HIT_CONTENT_CHARS],
                )

        hits = _filter_anti_info_hits(hits)
        hits = _promote_synthesis_url(hits, grounding_urls)
        return SearchResult(query=query, hits=hits, grounding_urls=grounding_urls)


class LightpandaSearch:
    """Compose a ``SerpProvider`` with lightpanda page rendering.

    Without an explicit ``serp`` argument, ``BingLightpandaSerp`` is used —
    backwards-compatible default. Tests can inject any ``SerpProvider``.
    """

    def __init__(
        self,
        *,
        serp: SerpProvider | None = None,
        top_k: int | None = None,
        fetch_pages: bool = True,
    ) -> None:
        settings = get_planner_settings()
        self._serp: SerpProvider = serp if serp is not None else BingLightpandaSerp()
        self._top_k = top_k if top_k is not None else settings.search_top_k
        self._fetch_pages = fetch_pages

    def search(self, query: str, *, location: str | None = None) -> SearchResult:
        raw_hits = self._serp.serp(query, top_k=self._top_k, location=location)
        hits: list[SearchHit] = []
        for raw in raw_hits:
            final_url = _resolve_bing_redirect(raw.url) if _is_bing_redirect(raw.url) else raw.url
            page = self._render_page(final_url, fallback="") if self._fetch_pages else ""
            content = _compose_content(snippet=raw.snippet, page_markdown=page)
            hits.append(
                SearchHit(
                    title=raw.title,
                    url=final_url,
                    content=content[:_PER_HIT_CONTENT_CHARS],
                )
            )
        _log_hits(query, hits)
        return SearchResult(query=query, hits=hits)

    @staticmethod
    def _render_page(url: str, *, fallback: str) -> str:
        try:
            return fetch(url, dump="markdown", strip_mode="full")
        except (LightpandaTimeoutError, LightpandaError) as exc:
            log.info("page render failed for %s: %s — falling back to snippet" % (url, exc))  # noqa: UP031
            return fallback


_PREVIEW_CHARS = 220


def _compose_content(*, snippet: str, page_markdown: str) -> str:
    """Snippet first (query-relevant excerpt from Google), then full page.

    Serper snippets are typically 150-300 chars of text Google has already
    extracted for relevance to the query. Putting them at the head means the
    observer LLM sees the signal before any navigation chrome from the page
    render, even if the cap truncates the page tail.
    """
    snippet_clean = snippet.strip()
    page_clean = page_markdown.strip()
    if snippet_clean and page_clean:
        return f"{snippet_clean}\n\n---\n\n{page_clean}"
    return snippet_clean or page_clean


def _dedupe_grounding_urls(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for url in urls:
        if not url or url in seen:
            continue
        seen.add(url)
        deduped.append(url)
    return deduped


def _log_hits(query: str, hits: list[SearchHit]) -> None:
    """Emit a per-hit INFO trace so the observer's input is visible in logs.

    Each line shows title, URL, content size, and a short preview so you can
    eyeball whether the SERP returned anything extractable before blaming the
    observer LLM for ``confidence=low``.
    """
    if not hits:
        return
    log.info("search hits for %r:" % (query,))  # noqa: UP031
    for i, h in enumerate(hits, 1):
        preview = " ".join(h.content[:_PREVIEW_CHARS].split())
        log.info("  [%d] %d chars | %s" % (i, len(h.content), h.url))  # noqa: UP031
        log.info("      title: %s" % (h.title[:120],))  # noqa: UP031
        log.info("      preview: %s" % (preview,))  # noqa: UP031


def _parse_bing_serp(html_text: str, *, limit: int) -> list[SerpHit]:
    hits: list[SerpHit] = []
    for match in _RESULT_BLOCK_RE.finditer(html_text):
        block = match.group("body")
        anchor = _TITLE_ANCHOR_RE.search(block)
        if anchor is None:
            continue
        url = html.unescape(anchor.group("url"))
        title = _strip_html(anchor.group("title"))
        snippet_match = _SNIPPET_RE.search(block)
        snippet = _strip_html(snippet_match.group("snippet")) if snippet_match else ""
        if not (url and title):
            continue
        hits.append(SerpHit(title=title, url=url, snippet=snippet))
        if len(hits) >= limit:
            break
    return hits


def _strip_html(fragment: str) -> str:
    return _TAG_RE.sub("", html.unescape(fragment)).strip()


_LOCATION_ALIASES = {
    "usa": "United States",
    "us": "United States",
    "u.s.": "United States",
    "u.s.a.": "United States",
    "uk": "United Kingdom",
}


def _canonical_location(location: str) -> str:
    """Normalize country shorthand to Serper's preferred location format.

    Serper's location field accepts free-form strings but keys best on the
    canonical names Google uses internally. Empirically, ``USA`` produces
    weaker geo signal than ``United States``.
    """
    return _LOCATION_ALIASES.get(location.strip().lower(), location)


def _is_bing_redirect(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.netloc.lower() in _BING_REDIRECT_HOSTS and parsed.path.startswith("/ck/")


def _resolve_bing_redirect(url: str) -> str:
    """Decode a Bing ``/ck/a?...&u=<b64>`` redirect to the destination URL.

    Bing prepends a 2-character marker (e.g. ``a1``) to the base64 payload,
    which is otherwise standard urlsafe base64 (no padding). Returns the
    original URL unchanged if the parameter is absent or undecodable.
    """
    parsed = urllib.parse.urlparse(url)
    params = urllib.parse.parse_qs(parsed.query)
    encoded = params.get("u", [None])[0]
    if not encoded or len(encoded) <= 2:
        return url
    payload = encoded[2:]
    padding = "=" * (-len(payload) % 4)
    try:
        decoded = base64.urlsafe_b64decode(payload + padding).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError) as exc:
        log.info("could not decode Bing redirect param for %s: %s" % (url, exc))  # noqa: UP031
        return url
    if not decoded.startswith(("http://", "https://")):
        return url
    return decoded


__all__ = [
    "BingLightpandaSerp",
    "BraveAuthError",
    "BraveSerp",
    "FirecrawlAuthError",
    "FirecrawlSearch",
    "GeminiBackedSearch",
    "LightpandaSearch",
    "NoopSearch",
    "SearchProtocol",
    "SerpHit",
    "SerpProvider",
    "SerpProviderError",
    "SerperAuthError",
    "SerperSerp",
]
