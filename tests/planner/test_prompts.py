"""Unit tests for venturescope.planner.prompts.

Focus on the contract of ``planner_prompt`` — what it renders into the system
and user messages, particularly the ADR-0005 additions (composite-fields block,
canonical glossary, target_component requirement).
"""

from __future__ import annotations

from datetime import date

import pytest

from venturescope.planner.prompts import planner_prompt
from venturescope.planner.schema import BusinessIdea


def _idea() -> BusinessIdea:
    return BusinessIdea(
        description="office coffee subscription",
        location="Serbia",
        currency="EUR",
        constraints=[],
        today=date(2026, 5, 12),
        language="en",
    )


def test_planner_prompt_renders_composite_fields_block() -> None:
    """ADR-0005: composite (W-comp) fields appear as a dedicated block in the
    user message and the system message references target_component."""
    composite = [
        "revenue_streams[0].variable_cost_per_unit",
        "core.opex_marketing_monthly",
        "core.opex_other_monthly",
        "core.capex_initial",
    ]
    system, user = planner_prompt(
        idea=_idea(),
        schema_dict={},
        attempts={},
        notes=[],
        iterations=1,
        max_iters=10,
        field_sources={"core.capex_initial": "either"},
        missing=["core.capex_initial"],
        composite_fields=composite,
    )

    # System prompt teaches the W-comp rule and the glossary.
    assert "target_component" in system
    assert "Composite fields" in system or "composite fields" in system.lower()
    assert "Canonical financial glossary" in system
    assert "CAC" in system
    assert "FORBIDDEN" in system

    # User message lists each composite field.
    assert "Composite fields" in user
    for path in composite:
        assert path in user


def test_planner_prompt_handles_no_composite_fields() -> None:
    """When the profile has no composite fields, render a friendly default."""
    system, user = planner_prompt(
        idea=_idea(),
        schema_dict={},
        attempts={},
        notes=[],
        iterations=1,
        max_iters=10,
        field_sources={},
        missing=[],
        composite_fields=[],
    )
    assert "none — every field accepts a direct aggregate value" in user
    # Glossary still rendered even when no composite fields for this profile.
    assert "Canonical financial glossary" in system


# ---------------------------------------------------------------------------
# ADR-0005 §F.4: U+ref benchmark fetch
# ---------------------------------------------------------------------------


def test_u_plus_ref_benchmark_skipped_in_fake_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In fake-LLM mode the U+ref benchmark MUST be skipped (no real search)."""
    monkeypatch.setenv("VENTURESCOPE_FAKE_LLM", "1")
    # Reload settings caches so the env var takes effect.
    from venturescope import config as _config

    _config.get_settings.cache_clear()

    from venturescope.planner.agent import _fetch_u_plus_ref_benchmark

    result = _fetch_u_plus_ref_benchmark("revenue_streams[0].price_per_unit", _idea())
    assert result is None


def test_u_plus_ref_benchmark_returns_hint_and_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside fake mode, benchmark fetch returns trimmed synthesis + grounding URLs."""
    monkeypatch.delenv("VENTURESCOPE_FAKE_LLM", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from venturescope import config as _config

    _config.get_settings.cache_clear()

    from venturescope.planner import agent as agent_mod
    from venturescope.planner.schema import SearchHit, SearchResult

    class _FakeSearch:
        def search(self, query: str, *, location: str | None = None) -> SearchResult:
            return SearchResult(
                query=query,
                hits=[
                    SearchHit(
                        title="ADK synthesis",
                        url="https://gemini.google.com/",
                        content="Subscription prices in Serbia range €30–€90 per month.",
                    )
                ],
                grounding_urls=[
                    "https://gemini.google.com/",  # synthesis placeholder — must be dropped
                    "https://example.com/saas-pricing-cee",
                    "https://industry.example.com/serbia-subscription",
                ],
            )

    monkeypatch.setattr(agent_mod, "_search", lambda: _FakeSearch())

    result = agent_mod._fetch_u_plus_ref_benchmark("revenue_streams[0].price_per_unit", _idea())
    assert result is not None
    hint, urls = result
    assert "€30" in hint
    assert "gemini.google.com" not in urls
    assert urls == [
        "https://example.com/saas-pricing-cee",
        "https://industry.example.com/serbia-subscription",
    ]


def test_u_plus_ref_benchmark_skips_anti_info_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hits whose content is anti-info ("specific data is not available...",
    "I am unable to extract...", paywall notices) must be skipped — the next
    usable hit wins. This is the fix for the production bug where the user
    saw "Market reference: While specific data... is not available..." in
    the chat instead of a real benchmark.
    """
    monkeypatch.delenv("VENTURESCOPE_FAKE_LLM", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from venturescope import config as _config

    _config.get_settings.cache_clear()

    from venturescope.planner import agent as agent_mod
    from venturescope.planner.schema import SearchHit, SearchResult

    class _FakeSearch:
        def search(self, query: str, *, location: str | None = None) -> SearchResult:
            return SearchResult(
                query=query,
                hits=[
                    SearchHit(
                        title="bad",
                        url="https://example.com/a",
                        content=(
                            "While specific data on the typical monthly subscription "
                            "rate is not available, general market trends..."
                        ),
                    ),
                    SearchHit(
                        title="paywall",
                        url="https://example.com/b",
                        content="The page is behind a paywall.",
                    ),
                    SearchHit(
                        title="real",
                        url="https://example.com/c",
                        content=(
                            "Office coffee plans in Belgrade typically cost €25 per seat per month."
                        ),
                    ),
                ],
                grounding_urls=["https://example.com/c"],
            )

    monkeypatch.setattr(agent_mod, "_search", lambda: _FakeSearch())

    result = agent_mod._fetch_u_plus_ref_benchmark("revenue_streams[0].price_per_unit", _idea())
    assert result is not None
    hint, _urls = result
    assert "€25" in hint
    assert "not available" not in hint.lower()


def test_u_plus_ref_benchmark_filters_opaque_grounding_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``vertexaisearch.cloud.google.com/grounding-api-redirect/...`` URLs are
    opaque tokens, not real sources — they must NOT appear in the user-facing
    "Sources:" block.
    """
    monkeypatch.delenv("VENTURESCOPE_FAKE_LLM", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from venturescope import config as _config

    _config.get_settings.cache_clear()

    from venturescope.planner import agent as agent_mod
    from venturescope.planner.schema import SearchHit, SearchResult

    class _FakeSearch:
        def search(self, query: str, *, location: str | None = None) -> SearchResult:
            return SearchResult(
                query=query,
                hits=[
                    SearchHit(
                        title="real",
                        url="https://example.com/source",
                        content="Office coffee plans in Belgrade typically cost €25 per seat.",
                    )
                ],
                grounding_urls=[
                    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZ123",
                    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZ456",
                    "https://example.com/real-source",
                ],
            )

    monkeypatch.setattr(agent_mod, "_search", lambda: _FakeSearch())

    result = agent_mod._fetch_u_plus_ref_benchmark("revenue_streams[0].price_per_unit", _idea())
    assert result is not None
    _hint, urls = result
    for u in urls:
        assert "vertexaisearch.cloud.google.com" not in u
    assert urls == ["https://example.com/real-source"]


def test_u_plus_ref_benchmark_strips_masked_paywall_and_nav_chrome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Statista-style hits with masked numbers (``****``, ``$******m``) and
    Firecrawl markdown blobs ("Skip to main content", ``[text](url)`` links,
    ``---`` separators) must be either skipped or cleaned — the user must
    never see masked-paywall placeholders or raw markdown in the question.
    """
    monkeypatch.delenv("VENTURESCOPE_FAKE_LLM", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from venturescope import config as _config

    _config.get_settings.cache_clear()

    from venturescope.planner import agent as agent_mod
    from venturescope.planner.schema import SearchHit, SearchResult

    masked = (
        "Skip to main content\n\n"
        "In ****, Serbia's coffee market is projected to generate a "
        "revenue of US$******m. This market is anticipated to grow "
        "annually by ****% (CAGR *********).\n\n"
        "--- [Skip to main content](https://www.statista.com/x#main-content)\n\n"
        "1. [Market Insights](https://www.statista.com/x)"
    )
    clean = "Office coffee plans in Belgrade typically cost €25 per seat per month."

    class _FakeSearch:
        def search(self, query: str, *, location: str | None = None) -> SearchResult:
            return SearchResult(
                query=query,
                hits=[
                    SearchHit(title="statista", url="https://example.com/a", content=masked),
                    SearchHit(title="real", url="https://example.com/b", content=clean),
                ],
                grounding_urls=["https://example.com/b"],
            )

    monkeypatch.setattr(agent_mod, "_search", lambda: _FakeSearch())

    result = agent_mod._fetch_u_plus_ref_benchmark("revenue_streams[0].price_per_unit", _idea())
    assert result is not None
    hint, _urls = result
    # Masked-paywall hit must be skipped → real hit used.
    assert "€25" in hint
    # No raw markdown / nav chrome leaks through.
    assert "Skip to main content" not in hint
    assert "[Market Insights]" not in hint
    assert "---" not in hint
    assert "****" not in hint


def test_clean_hint_markup_strips_html_tag_anchors_headings_and_bullets() -> None:
    """Additional Firecrawl noise observed in production U+ref output: image
    tags as anchor text (``[<img class=foo>](url)``), markdown headings
    (``# Cheap coffee...``) and stray bullets (``- Consumption & Trends``)."""
    from venturescope.planner.agent import _clean_hint_markup

    raw = (
        "Data from the Specialty Coffee Association showed a 109% increase.\n"
        "[<img class=foo>](http://www.globalcoffeeawards.com/)\n"
        "[<img>](https://pdgmediaagency.com/)\n"
        "- Consumption & Trends\n"
        "# Cheap coffee subscriptions erode margins"
    )
    out = _clean_hint_markup(raw)
    assert "Data from the Specialty Coffee Association" in out
    assert "http" not in out  # no bare URLs leak
    assert "<img" not in out
    # Headings and bullets are stripped of their markdown markers.
    assert "# " not in out
    assert "- Consumption" not in out


def test_clean_hint_markup_strips_links_and_separators_and_nav() -> None:
    from venturescope.planner.agent import _clean_hint_markup

    raw = (
        "Skip to main content   \n\n"
        "Office coffee plans typically cost [€25 per seat](https://example.com/p) "
        "per month. --- ![logo](https://x/y.png) [Skip to content](https://x/skip)"
    )
    out = _clean_hint_markup(raw)
    assert out.startswith("Office coffee plans")
    assert "[" not in out
    assert "https://" not in out
    assert "---" not in out
    assert "Skip to" not in out


def test_has_masked_payload_detects_multiple_mask_runs() -> None:
    from venturescope.planner.agent import _has_masked_payload

    assert _has_masked_payload("revenue of US$******m. grow by ****% (CAGR *********)")
    # A single emphasis-like run shouldn't trip the detector.
    assert not _has_masked_payload("the price is ***high*** but other figures are 12 EUR")
    assert not _has_masked_payload("no masks at all here, real numbers like 12.5%")


def test_u_plus_ref_benchmark_returns_none_when_no_hint_and_no_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If every hit is anti-info AND every grounding URL is opaque, return None
    so ask_user_node falls back to a plain question (no "Market reference:" or
    "Sources:" appended at all)."""
    monkeypatch.delenv("VENTURESCOPE_FAKE_LLM", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from venturescope import config as _config

    _config.get_settings.cache_clear()

    from venturescope.planner import agent as agent_mod
    from venturescope.planner.schema import SearchHit, SearchResult

    class _FakeSearch:
        def search(self, query: str, *, location: str | None = None) -> SearchResult:
            return SearchResult(
                query=query,
                hits=[
                    SearchHit(
                        title="bad",
                        url="https://vertexaisearch.cloud.google.com/grounding-api-redirect/x",
                        content="I am unable to extract the requested information.",
                    )
                ],
                grounding_urls=[
                    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/x",
                ],
            )

    monkeypatch.setattr(agent_mod, "_search", lambda: _FakeSearch())

    result = agent_mod._fetch_u_plus_ref_benchmark("revenue_streams[0].price_per_unit", _idea())
    assert result is None
