"""Tests for :class:`GeminiBackedSearch` driven by :class:`FakeLLMClient`.

The backend post-processes a ``GroundedResult`` from any :class:`LLMClient`,
so these tests script ``FakeLLMClient`` queues and verify the post-processing
pipeline (synthesis seeding, anti-info filter, URL dedupe, Vertex-token
resolution, synthesis-URL promotion) plus argument propagation, without any
``google.adk`` / ``google.genai`` imports.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from venturescope.config import Settings
from venturescope.llm.client import GroundedResult, GroundingUrl
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.logging_decorator import LoggingLLMClient
from venturescope.planner import search as search_mod
from venturescope.planner.search import ADK_SYNTHESIS_URL, GeminiBackedSearch


def _make_backend(
    *,
    grounded: list[GroundedResult] | None = None,
    url_responses: dict[str, GroundedResult] | None = None,
    crawl: bool = False,
    top_k: int | None = None,
    wrap_logging: bool = False,
) -> tuple[GeminiBackedSearch, FakeLLMClient]:
    fake = FakeLLMClient(
        grounded_responses=grounded or [],
        url_responses=url_responses or {},
    )
    client = LoggingLLMClient(fake, max_payload_chars=200) if wrap_logging else fake
    backend = GeminiBackedSearch(llm=client, crawl=crawl, top_k=top_k)
    return backend, fake


def test_search_happy_path_two_hits() -> None:
    grounded = GroundedResult(
        text="Combined synthesis blob.",
        grounding_urls=[
            GroundingUrl(url="https://alpha.example/", title="Alpha"),
            GroundingUrl(url="https://beta.example/", title="Beta"),
        ],
    )
    url_responses = {
        "https://alpha.example/": GroundedResult(
            text="Per-URL content for alpha.", grounding_urls=[]
        ),
        "https://beta.example/": GroundedResult(
            text="Per-URL content for beta.", grounding_urls=[]
        ),
    }
    backend, _ = _make_backend(
        grounded=[grounded], url_responses=url_responses, crawl=True, top_k=5
    )

    result = backend.search("what is X?")

    assert result.query == "what is X?"
    assert len(result.hits) == 3
    assert result.hits[0].title == "ADK synthesis"
    assert result.hits[0].url == "https://alpha.example/"
    assert [h.url for h in result.hits[1:]] == [
        "https://alpha.example/",
        "https://beta.example/",
    ]
    assert result.hits[1].content == "Per-URL content for alpha."
    assert result.hits[2].content == "Per-URL content for beta."
    assert result.grounding_urls == ["https://alpha.example/", "https://beta.example/"]


def test_search_synthesis_text_seeded_into_hit_content() -> None:
    grounded = GroundedResult(
        text="syn",
        grounding_urls=[
            GroundingUrl(url="https://alpha.example/", title="Alpha"),
            GroundingUrl(url="https://beta.example/", title="Beta"),
        ],
    )
    backend, _ = _make_backend(grounded=[grounded], crawl=False)

    result = backend.search("q")

    assert len(result.hits) == 3
    for hit in result.hits:
        assert hit.content == "syn"


def test_search_applies_anti_info_filter() -> None:
    # Synthesis hit is preserved unconditionally even when content starts with
    # an apology; only per-source hits are aggressively filtered. See
    # _filter_anti_info_hits in planner/search.py.
    grounded = GroundedResult(
        text="I apologize, but data is limited. Still, prices range around $25.",
        grounding_urls=[
            GroundingUrl(url="https://bad.example/", title="Bad"),
            GroundingUrl(url="https://real.example/", title="Real"),
        ],
    )
    url_responses = {
        "https://bad.example/": GroundedResult(
            text="I apologize, but the URL provided does not contain the data.",
            grounding_urls=[],
        ),
        "https://real.example/": GroundedResult(
            text="Office plans cost $25 per seat per month.", grounding_urls=[]
        ),
    }
    backend, _ = _make_backend(
        grounded=[grounded], url_responses=url_responses, crawl=True, top_k=5
    )

    result = backend.search("q")

    urls = [h.url for h in result.hits]
    assert urls.count("https://bad.example/") == 1
    bad_hits = [h for h in result.hits if h.url == "https://bad.example/"]
    assert len(bad_hits) == 1
    assert bad_hits[0].title == "ADK synthesis"
    assert "https://real.example/" in urls


def test_search_dedupes_grounding_urls() -> None:
    grounded = GroundedResult(
        text="syn",
        grounding_urls=[
            GroundingUrl(url="https://alpha.example/", title="Alpha"),
            GroundingUrl(url="https://alpha.example/", title="Alpha duplicate"),
            GroundingUrl(url="https://beta.example/", title="Beta"),
        ],
    )
    backend, _ = _make_backend(grounded=[grounded], crawl=False)

    result = backend.search("q")

    assert result.grounding_urls == ["https://alpha.example/", "https://beta.example/"]


def test_search_promotes_synthesis_url_placeholder() -> None:
    # Helper-level coverage: _promote_synthesis_url preserves
    # title/content/published_date/score and only rewrites the URL.
    synthesis = search_mod.SearchHit(
        title="ADK synthesis",
        url=ADK_SYNTHESIS_URL,
        content="In Belgrade, prices range $25-$100 per office.",
        published_date="2024-01-01",
        score=0.42,
    )
    other = search_mod.SearchHit(
        title="caffico.example",
        url="https://caffico.example/",
        content="Plans starting at $30 per office.",
    )

    out = search_mod._promote_synthesis_url(
        [synthesis, other],
        grounding_urls=["https://caffico.example/", "https://other.example/"],
    )

    assert out[0].url == "https://caffico.example/"
    assert out[0].title == "ADK synthesis"
    assert out[0].content == synthesis.content
    assert out[0].published_date == "2024-01-01"
    assert out[0].score == 0.42
    assert out[1].url == "https://caffico.example/"
    assert out[1].title == "caffico.example"


def test_search_promote_synthesis_url_noop_when_grounding_empty() -> None:
    synthesis = search_mod.SearchHit(title="ADK synthesis", url=ADK_SYNTHESIS_URL, content="...")
    out = search_mod._promote_synthesis_url([synthesis], grounding_urls=[])
    assert out[0].url == ADK_SYNTHESIS_URL


def test_search_promote_synthesis_url_skips_synthesis_url_in_grounding_list() -> None:
    synthesis = search_mod.SearchHit(title="ADK synthesis", url=ADK_SYNTHESIS_URL, content="...")
    out = search_mod._promote_synthesis_url(
        [synthesis],
        grounding_urls=[ADK_SYNTHESIS_URL, "https://real.example/"],
    )
    assert out[0].url == "https://real.example/"


def test_search_resolves_vertex_token_url() -> None:
    grounded = GroundedResult(
        text="syn",
        grounding_urls=[
            GroundingUrl(
                url="https://vertexaisearch.cloud.google.com/grounding-api-redirect/A",
                title="alpha.example",
            ),
            GroundingUrl(
                url="https://vertexaisearch.cloud.google.com/grounding-api-redirect/B",
                title="beta.example",
            ),
        ],
    )
    backend, _ = _make_backend(grounded=[grounded], crawl=False)

    result = backend.search("q")

    urls = [h.url for h in result.hits]
    assert all("vertexaisearch" not in u for u in urls)
    assert urls == [
        "https://alpha.example/",
        "https://alpha.example/",
        "https://beta.example/",
    ]
    assert result.grounding_urls == ["https://alpha.example/", "https://beta.example/"]


def test_search_handles_empty_grounded_result() -> None:
    grounded = GroundedResult(text="", grounding_urls=[])
    backend, _ = _make_backend(grounded=[grounded], crawl=False)

    result = backend.search("q")

    assert result.hits == []
    assert result.grounding_urls == []


def test_search_handles_url_extract_failure() -> None:
    # When per-URL extraction returns empty text the seeded synthesis content
    # is kept (no overwrite); other URLs with real text are still populated.
    # The whole search MUST NOT abort on a single extraction miss.
    grounded = GroundedResult(
        text="seed-from-synthesis",
        grounding_urls=[
            GroundingUrl(url="https://alpha.example/", title="Alpha"),
            GroundingUrl(url="https://beta.example/", title="Beta"),
        ],
    )
    url_responses = {
        "https://alpha.example/": GroundedResult(text="", grounding_urls=[]),
        "https://beta.example/": GroundedResult(text="Real beta content.", grounding_urls=[]),
    }
    backend, _ = _make_backend(
        grounded=[grounded], url_responses=url_responses, crawl=True, top_k=5
    )

    result = backend.search("q")

    by_url = {h.url: h for h in result.hits if h.title != "ADK synthesis"}
    assert by_url["https://alpha.example/"].content == "seed-from-synthesis"
    assert by_url["https://beta.example/"].content == "Real beta content."


def test_search_logs_exactly_one_invocation_per_call(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    # The bridge fixture is REQUIRED: LoggingLLMClient emits via loguru, and
    # without the bridge ``caplog`` cannot see the bound ``event`` / ``method``
    # extras that the assertions below filter on.
    loguru_caplog_bridge(
        Settings(database_url="postgresql+psycopg://u:p@h/d"),
        logger_name="venturescope.llm.invocation",
    )
    grounded = GroundedResult(
        text="syn",
        grounding_urls=[
            GroundingUrl(url="https://alpha.example/", title="Alpha"),
            GroundingUrl(url="https://beta.example/", title="Beta"),
        ],
    )
    url_responses = {
        "https://alpha.example/": GroundedResult(text="content-a", grounding_urls=[]),
        "https://beta.example/": GroundedResult(text="content-b", grounding_urls=[]),
    }
    backend, _ = _make_backend(
        grounded=[grounded],
        url_responses=url_responses,
        crawl=True,
        top_k=5,
        wrap_logging=True,
    )

    with caplog.at_level(logging.INFO, logger="venturescope.llm.invocation"):
        backend.search("q")

    def _by(event: str, method: str) -> list[logging.LogRecord]:
        return [
            r
            for r in caplog.records
            if getattr(r, "event", None) == event and getattr(r, "method", None) == method
        ]

    assert len(_by("llm.invocation.start", "grounded_web_search")) == 1
    assert len(_by("llm.invocation.success", "grounded_web_search")) == 1
    assert len(_by("llm.invocation.start", "extract_url_content")) == 2
    assert len(_by("llm.invocation.success", "extract_url_content")) == 2


def test_search_propagates_location_argument() -> None:
    class _RecordingFake(FakeLLMClient):
        def __init__(
            self,
            *,
            grounded_responses: list[GroundedResult] | None = None,
            url_responses: dict[str, GroundedResult] | None = None,
        ) -> None:
            super().__init__(
                grounded_responses=grounded_responses,
                url_responses=url_responses,
            )
            self.grounded_calls: list[tuple[str, str | None]] = []

        def grounded_web_search(self, query: str, *, location: str | None = None) -> GroundedResult:
            self.grounded_calls.append((query, location))
            return super().grounded_web_search(query, location=location)

    fake = _RecordingFake(
        grounded_responses=[GroundedResult(text="syn", grounding_urls=[])],
    )
    backend = GeminiBackedSearch(llm=fake, crawl=False)

    backend.search("what is X?", location="United States")

    assert fake.grounded_calls == [("what is X?", "United States")]
