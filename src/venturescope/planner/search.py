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

import asyncio
import base64
import binascii
import html
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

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
_ADK_APP_NAME = "venturescope_planner"
_ADK_USER_ID = "venturescope"

_T = TypeVar("_T")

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


class GoogleAdkAuthError(SerpProviderError):
    pass


class GoogleGenaiAuthError(SerpProviderError):
    pass


class SerpProvider(Protocol):
    def serp(self, query: str, *, top_k: int, location: str | None = None) -> list[SerpHit]: ...


class SearchProtocol(Protocol):
    def search(self, query: str, *, location: str | None = None) -> SearchResult: ...


@dataclass(frozen=True, slots=True)
class _GroundingUrl:
    url: str
    title: str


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


@dataclass(frozen=True, slots=True)
class _GroundedSearch:
    text: str
    urls: list[_GroundingUrl]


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


class GoogleAdkSearch:
    """Google ADK grounded search with optional per-URL URL-context extraction.

    Supports an ordered list of fallback API keys:
    ``GOOGLE_API_KEY_FALLBACK``, ``GOOGLE_API_KEY_FALLBACK_2``, … On HTTP
    401/403/429 (auth/quota) or after the §B bounded-retry budget on
    503/UNAVAILABLE is exhausted, the backend rotates to the next key,
    rebuilds the ADK runners, and retries. Rotation is sticky for the rest
    of the process lifetime.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        crawl: bool = False,
        request_timeout_s: float = 30.0,
    ) -> None:
        del request_timeout_s  # ADK runner does not expose a per-call timeout in this surface.
        self._model = _validate_adk_model(model)
        self._api_keys = _resolve_google_api_keys(
            api_key,
            error_cls=GoogleAdkAuthError,
            backend_name="Google ADK",
        )
        self._active_idx = 0
        self._crawl = crawl
        self._top_k = get_planner_settings().search_top_k

        try:
            from google.adk.agents import Agent
            from google.adk.runners import InMemoryRunner
            from google.adk.tools import google_search, url_context
            from google.genai import types as genai_types
        except ImportError as exc:
            raise GoogleAdkAuthError(
                "google-adk is required for the Google ADK search backend"
            ) from exc

        self._Agent = Agent
        self._InMemoryRunner = InMemoryRunner
        self._google_search_tool = google_search
        self._url_context_tool = url_context
        self._types = genai_types
        self._build_runners()

    @property
    def model(self) -> str:
        return self._model

    @property
    def crawl(self) -> bool:
        return self._crawl

    def _build_runners(self) -> None:
        os.environ["GOOGLE_API_KEY"] = self._api_keys[self._active_idx]
        self._search_runner = self._InMemoryRunner(
            agent=self._Agent(
                name="venturescope_search_agent",
                model=self._model,
                instruction="Use Google Search to answer with cited sources.",
                tools=[self._google_search_tool],
            ),
            app_name=_ADK_APP_NAME,
        )
        self._url_runner = self._InMemoryRunner(
            agent=self._Agent(
                name="venturescope_url_context_agent",
                model=self._model,
                instruction=(
                    "Use URL context to extract concise factual page content from supplied URLs."
                ),
                tools=[self._url_context_tool],
            ),
            app_name=_ADK_APP_NAME,
        )

    def _rotate_key(self) -> bool:
        if self._active_idx + 1 >= len(self._api_keys):
            return False
        self._active_idx += 1
        log.warning(
            f"Google ADK: rotating to fallback GOOGLE_API_KEY "
            f"(#{self._active_idx + 1} of {len(self._api_keys)})"
        )
        self._build_runners()
        return True

    def search(self, query: str, *, location: str | None = None) -> SearchResult:
        same_key_transient_retries = 0
        while True:
            try:
                grounded = _run_adk_async(self._grounded_search(query, location=location))
            except Exception as exc:
                if _is_google_auth_or_quota_error(exc):
                    if self._rotate_key():
                        same_key_transient_retries = 0
                        continue
                    log.warning(
                        f"Google ADK auth/quota error, no fallback key for {query!r}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    return SearchResult(query=query, hits=[])
                if _is_transient_unavailable(exc):
                    if same_key_transient_retries < _TRANSIENT_RETRIES_PER_KEY:
                        same_key_transient_retries += 1
                        log.warning(
                            f"Google ADK transient ({type(exc).__name__}) for {query!r}; "
                            f"retry {same_key_transient_retries}/{_TRANSIENT_RETRIES_PER_KEY} "
                            f"after {_TRANSIENT_BACKOFF_S}s backoff"
                        )
                        time.sleep(_TRANSIENT_BACKOFF_S)
                        continue
                    if self._rotate_key():
                        # No further retries on the new key — one attempt only.
                        same_key_transient_retries = _TRANSIENT_RETRIES_PER_KEY
                        log.warning(
                            "Google ADK persistent transient errors; rotated key and "
                            f"retrying once for {query!r}"
                        )
                        continue
                log.warning(f"Google ADK search failed for {query!r}: {type(exc).__name__}: {exc}")
                return SearchResult(query=query, hits=[])
            break

        try:
            hits = [
                SearchHit(
                    title="ADK synthesis",
                    url=ADK_SYNTHESIS_URL,
                    content=_compose_content(
                        snippet=grounded.text,
                        page_markdown="",
                    )[:_PER_HIT_CONTENT_CHARS],
                )
            ]
            grounding_urls = [
                _resolve_grounding_hit_url(u.url, u.title)
                for u in _dedupe_grounding_urls(grounded.urls)
                if u.url
            ]
            if self._crawl:
                for grounded_url in _dedupe_grounding_urls(grounded.urls)[: self._top_k]:
                    # Per-URL extraction failures (most commonly 429 quota on
                    # url_context after grounded_search succeeded) MUST NOT
                    # abort the whole search — the synthesis hit + any
                    # already-extracted URL hits are still valuable to the
                    # observer. Catch and skip individually.
                    try:
                        content = _run_adk_async(self._extract_url(query, grounded_url.url))
                    except Exception as exc:  # noqa: BLE001
                        log.warning(
                            f"ADK url_context failed for {grounded_url.url}: "
                            f"{type(exc).__name__}: {exc} — keeping synthesis + other hits"
                        )
                        continue
                    if not content:
                        log.warning(
                            f"ADK url_context returned empty content for {grounded_url.url} "
                            f"and query {query!r}"
                        )
                        continue
                    hits.append(
                        SearchHit(
                            title=grounded_url.title or grounded_url.url,
                            url=_resolve_grounding_hit_url(grounded_url.url, grounded_url.title),
                            content=content[:_PER_HIT_CONTENT_CHARS],
                        )
                    )
        except Exception as exc:
            log.warning(f"Google ADK search failed for {query!r}: {type(exc).__name__}: {exc}")
            return SearchResult(query=query, hits=[])

        hits = _filter_anti_info_hits(hits)
        hits = _promote_synthesis_url(hits, grounding_urls)
        _log_hits(query, hits)
        return SearchResult(query=query, hits=hits, grounding_urls=grounding_urls)

    async def _grounded_search(self, query: str, *, location: str | None) -> _GroundedSearch:
        prompt = _adk_search_prompt(query, location=location)
        text_parts: list[str] = []
        urls: list[_GroundingUrl] = []
        async for event in self._run(prompt, runner=self._search_runner):
            text_parts.extend(_event_text_parts(event))
            urls.extend(_event_grounding_urls(event))
        return _GroundedSearch(text="\n".join(text_parts).strip(), urls=urls)

    async def _extract_url(self, query: str, url: str) -> str:
        prompt = _adk_url_context_prompt(query=query, url=url)
        text_parts: list[str] = []
        async for event in self._run(prompt, runner=self._url_runner):
            text_parts.extend(_event_text_parts(event))
        return "\n".join(text_parts).strip()

    async def _run(self, prompt: str, *, runner: Any) -> AsyncIterator[Any]:
        session = await runner.session_service.create_session(
            app_name=_ADK_APP_NAME,
            user_id=_ADK_USER_ID,
        )
        content = self._types.Content(
            role="user",
            parts=[self._types.Part(text=prompt)],
        )
        async for event in runner.run_async(
            user_id=_ADK_USER_ID,
            session_id=session.id,
            new_message=content,
        ):
            yield event


class GoogleGenaiSearch:
    """Direct ``google.genai`` fallback mirroring the Google ADK search contract.

    Same multi-key rotation behaviour as :class:`GoogleAdkSearch`: scans
    ``GOOGLE_API_KEY_FALLBACK``, ``GOOGLE_API_KEY_FALLBACK_2``, … and rotates
    on auth/quota or persistent 5xx errors. Rotation is sticky.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        crawl: bool = False,
        request_timeout_s: float = 30.0,
    ) -> None:
        del request_timeout_s  # google.genai call timeout is not exposed in this minimal surface.
        self._model = _validate_adk_model(model)
        self._api_keys = _resolve_google_api_keys(
            api_key,
            error_cls=GoogleGenaiAuthError,
            backend_name="Google genai",
        )
        self._active_idx = 0
        self._crawl = crawl
        self._top_k = get_planner_settings().search_top_k

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GoogleGenaiAuthError(
                "google.genai is required for the Google genai search backend"
            ) from exc

        self._genai = genai
        self._types = types
        self._build_client()

    @property
    def model(self) -> str:
        return self._model

    @property
    def crawl(self) -> bool:
        return self._crawl

    def _build_client(self) -> None:
        self._client = self._genai.Client(api_key=self._api_keys[self._active_idx])

    def _rotate_key(self) -> bool:
        if self._active_idx + 1 >= len(self._api_keys):
            return False
        self._active_idx += 1
        log.warning(
            f"Google genai: rotating to fallback GOOGLE_API_KEY "
            f"(#{self._active_idx + 1} of {len(self._api_keys)})"
        )
        self._build_client()
        return True

    def search(self, query: str, *, location: str | None = None) -> SearchResult:
        same_key_transient_retries = 0
        while True:
            try:
                grounded = self._grounded_search(query, location=location)
            except Exception as exc:
                if _is_google_auth_or_quota_error(exc):
                    if self._rotate_key():
                        same_key_transient_retries = 0
                        continue
                    log.warning(
                        f"Google genai auth/quota error, no fallback key for {query!r}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    return SearchResult(query=query, hits=[])
                if _is_transient_unavailable(exc):
                    if same_key_transient_retries < _TRANSIENT_RETRIES_PER_KEY:
                        same_key_transient_retries += 1
                        log.warning(
                            f"Google genai transient ({type(exc).__name__}) for {query!r}; "
                            f"retry {same_key_transient_retries}/{_TRANSIENT_RETRIES_PER_KEY} "
                            f"after {_TRANSIENT_BACKOFF_S}s backoff"
                        )
                        time.sleep(_TRANSIENT_BACKOFF_S)
                        continue
                    if self._rotate_key():
                        same_key_transient_retries = _TRANSIENT_RETRIES_PER_KEY
                        log.warning(
                            "Google genai persistent transient errors; rotated key and "
                            f"retrying once for {query!r}"
                        )
                        continue
                log.warning(
                    f"Google genai search failed for {query!r}: {type(exc).__name__}: {exc}"
                )
                return SearchResult(query=query, hits=[])
            break

        try:
            hits = [
                SearchHit(
                    title="ADK synthesis",
                    url=ADK_SYNTHESIS_URL,
                    content=_compose_content(
                        snippet=grounded.text,
                        page_markdown="",
                    )[:_PER_HIT_CONTENT_CHARS],
                )
            ]
            grounding_urls = [
                _resolve_grounding_hit_url(u.url, u.title)
                for u in _dedupe_grounding_urls(grounded.urls)
                if u.url
            ]
            if self._crawl:
                for grounded_url in _dedupe_grounding_urls(grounded.urls)[: self._top_k]:
                    try:
                        content = self._extract_url(query, grounded_url.url)
                    except Exception as exc:  # noqa: BLE001
                        log.warning(
                            f"genai url_context failed for {grounded_url.url}: "
                            f"{type(exc).__name__}: {exc} — keeping synthesis + other hits"
                        )
                        continue
                    if not content:
                        log.warning(
                            f"genai url_context returned empty content for {grounded_url.url} "
                            f"and query {query!r}"
                        )
                        continue
                    hits.append(
                        SearchHit(
                            title=grounded_url.title or grounded_url.url,
                            url=_resolve_grounding_hit_url(grounded_url.url, grounded_url.title),
                            content=content[:_PER_HIT_CONTENT_CHARS],
                        )
                    )
        except Exception as exc:
            log.warning(f"Google genai search failed for {query!r}: {type(exc).__name__}: {exc}")
            return SearchResult(query=query, hits=[])

        hits = _filter_anti_info_hits(hits)
        hits = _promote_synthesis_url(hits, grounding_urls)
        _log_hits(query, hits)
        return SearchResult(query=query, hits=hits, grounding_urls=grounding_urls)

    def _grounded_search(self, query: str, *, location: str | None) -> _GroundedSearch:
        response = self._client.models.generate_content(
            model=self._model,
            contents=_adk_search_prompt(query, location=location),
            config=self._types.GenerateContentConfig(
                tools=[self._types.Tool(google_search=self._types.GoogleSearch())]
            ),
        )
        return _GroundedSearch(
            text=(getattr(response, "text", "") or "").strip(),
            urls=_genai_grounding_urls(response),
        )

    def _extract_url(self, query: str, url: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=_adk_url_context_prompt(query=query, url=url),
            config=self._types.GenerateContentConfig(
                tools=[self._types.Tool(url_context=self._types.UrlContext())]
            ),
        )
        return (getattr(response, "text", "") or "").strip()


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


def _validate_adk_model(model: str) -> str:
    stripped = model.strip()
    if not stripped:
        raise ValueError("model must be a non-empty string")
    return stripped


def _resolve_google_api_key(
    api_key: str | None,
    *,
    error_cls: type[SerpProviderError],
    backend_name: str,
) -> str:
    key = api_key if api_key is not None else os.getenv("GOOGLE_API_KEY")
    if not key or not key.strip():
        raise error_cls(f"GOOGLE_API_KEY is required for the {backend_name} search backend")
    return key.strip()


_MAX_NUMBERED_FALLBACK_KEYS = 9


def _resolve_google_api_keys(
    api_key: str | None,
    *,
    error_cls: type[SerpProviderError],
    backend_name: str,
) -> list[str]:
    """Return the ordered list of API keys for Google backends.

    If ``api_key`` is given explicitly, it is the only key (no env fallback).
    Otherwise reads ``GOOGLE_API_KEY`` (primary) and any of these fallbacks
    in order:
      - ``GOOGLE_API_KEY_FALLBACK``
      - ``GOOGLE_API_KEY_FALLBACK_2``, ``GOOGLE_API_KEY_FALLBACK_3``, …
        up to ``_{_MAX_NUMBERED_FALLBACK_KEYS}`` (scanning stops at the
        first missing/empty variable).
    Duplicates are filtered while preserving order.
    """
    if api_key is not None:
        primary = api_key.strip()
        if not primary:
            raise error_cls(f"GOOGLE_API_KEY is required for the {backend_name} search backend")
        return [primary]

    keys: list[str] = []

    def _append(value: str) -> None:
        v = (value or "").strip()
        if v and v not in keys:
            keys.append(v)

    _append(os.getenv("GOOGLE_API_KEY") or "")
    _append(os.getenv("GOOGLE_API_KEY_FALLBACK") or "")
    for index in range(2, _MAX_NUMBERED_FALLBACK_KEYS + 1):
        value = os.getenv(f"GOOGLE_API_KEY_FALLBACK_{index}")
        if value is None or not value.strip():
            break
        _append(value)

    if not keys:
        raise error_cls(f"GOOGLE_API_KEY is required for the {backend_name} search backend")
    return keys


_GOOGLE_AUTH_QUOTA_TOKENS = (
    "RESOURCE_EXHAUSTED",
    "ResourceExhausted",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "API key not valid",
    "API_KEY_INVALID",
    "quota",
    "Quota",
    # The 429 doc URL Google ADK includes in its mitigation message:
    "error-code-429",
)


def _is_google_auth_or_quota_error(exc: BaseException) -> bool:
    """Detect 401/403/429-style errors from google.genai / google.adk surfaces.

    The genai SDK raises ``ClientError``/``APIError`` subclasses that expose
    HTTP ``code`` or ``status_code``; ADK wraps the same. We probe both, the
    full class-name chain (some ADK errors like ``_ResourceExhaustedError``
    carry the signal only in the exception type, not the message body), and
    fall back to scanning the message for the canonical Google error tokens.
    """
    for attr in ("code", "status_code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and value in (401, 403, 429):
            return True
    # Class name often carries the signal even when the message body does not
    # (observed in production: ``_ResourceExhaustedError`` whose ``str(exc)``
    # only contained the docs URL, no canonical token).
    class_names = " ".join(t.__name__ for t in type(exc).__mro__)
    text = f"{class_names}\n{exc!s}"
    if any(token in text for token in _GOOGLE_AUTH_QUOTA_TOKENS):
        return True
    # HTTP code may appear as a bare token in the message body.
    return any(f" {code}" in text or text.startswith(str(code)) for code in (401, 403, 429))


_GOOGLE_TRANSIENT_TOKENS = (
    "UNAVAILABLE",
    "INTERNAL",
    "DEADLINE_EXCEEDED",
    "high demand",
    "Service Unavailable",
    "currently experiencing",
)


def _is_transient_unavailable(exc: BaseException) -> bool:
    """Detect 5xx / UNAVAILABLE-style transient errors from Google APIs.

    These are short-lived server-side throttles or capacity spikes (most
    commonly ``503 UNAVAILABLE`` from ``gemini-2.5-flash`` during peak load).
    Per ADR-0005 they should trigger a bounded same-key retry, then a key
    rotation, rather than collapsing immediately to ``0 hits``.
    """
    for attr in ("code", "status_code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and 500 <= value < 600:
            return True
    text = str(exc)
    if any(token in text for token in _GOOGLE_TRANSIENT_TOKENS):
        return True
    return any(f" {code}" in text or text.startswith(str(code)) for code in (500, 502, 503, 504))


# ADR-0005 §B: bounded retry policy for transient 5xx errors.
_TRANSIENT_RETRIES_PER_KEY = 1
_TRANSIENT_BACKOFF_S = 2.0


def _run_adk_async(coro: Coroutine[Any, Any, _T]) -> _T:
    return asyncio.run(coro)


def _adk_search_prompt(query: str, *, location: str | None) -> str:
    location_prefix = f"Location: {_canonical_location(location)}\n" if location else ""
    return (
        f"{location_prefix}Search the web for factual evidence relevant to this planner query.\n"
        f"Query: {query}\n"
        "Return a concise grounded synthesis and cite source URLs via grounding metadata."
    )


def _adk_url_context_prompt(*, query: str, url: str) -> str:
    return (
        "Extract concise factual content relevant to this query from the URL.\n"
        f"Query: {query}\n"
        f"URL: {url}\n"
        "Return only the extracted content, not a general summary."
    )


def _event_text_parts(event: Any) -> list[str]:
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", []) or []
    return [text.strip() for part in parts if (text := getattr(part, "text", "")).strip()]


def _event_grounding_urls(event: Any) -> list[_GroundingUrl]:
    metadata = getattr(event, "grounding_metadata", None)
    return _grounding_urls_from_metadata(metadata)


def _genai_grounding_urls(response: Any) -> list[_GroundingUrl]:
    urls: list[_GroundingUrl] = []
    for candidate in getattr(response, "candidates", []) or []:
        urls.extend(_grounding_urls_from_metadata(getattr(candidate, "grounding_metadata", None)))
    return urls


def _grounding_urls_from_metadata(metadata: Any) -> list[_GroundingUrl]:
    urls: list[_GroundingUrl] = []
    for chunk in getattr(metadata, "grounding_chunks", []) or []:
        web = getattr(chunk, "web", None)
        url = (getattr(web, "uri", "") or "").strip()
        if not url:
            continue
        title = (getattr(web, "title", "") or "").strip()
        urls.append(_GroundingUrl(url=url, title=title))
    return urls


def _dedupe_grounding_urls(urls: list[_GroundingUrl]) -> list[_GroundingUrl]:
    seen: set[str] = set()
    deduped: list[_GroundingUrl] = []
    for grounding_url in urls:
        if grounding_url.url in seen:
            continue
        seen.add(grounding_url.url)
        deduped.append(grounding_url)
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
    "GoogleAdkAuthError",
    "GoogleAdkSearch",
    "GoogleGenaiAuthError",
    "GoogleGenaiSearch",
    "LightpandaSearch",
    "NoopSearch",
    "SearchProtocol",
    "SerpHit",
    "SerpProvider",
    "SerpProviderError",
    "SerperAuthError",
    "SerperSerp",
]
