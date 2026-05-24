"""Map-reduce engine for one ``search_sub_metric`` tool call.

Pipeline (all stages have their own short helper):

1.  Cache lookup — ``search_cache`` table; positive AND negative hits
    short-circuit the rest of the pipeline.
2.  Grounded ADK call — one ``GoogleAdkSearch.grounded_search`` to get
    synthesis text + grounding URLs.
3.  HEAD-resolve — follow Vertex redirect URLs to their real domain via
    HTTP HEAD (cached in-process). Replaces the title-as-hostname hack
    used by the pre-refactor backend.
4.  Fetch — top-K URLs via lightpanda + trafilatura, also pulling an
    HTML metadata publish date before content truncation.
5.  Map (weak LLM × N, parallel) — extract one numeric value per source
    along with quote, currency, date, relevance.
6.  FX convert — LLM-based ISO 4217 conversion with an in-process cache.
7.  Filter — keep only primary/supporting sources that produced a value.
8.  Synthesis gate — if no real (non-gemini.google.com) source remains,
    return ``FieldEvidence(value=None, confidence="low")`` and cache it.
9.  Reduce (strong LLM) — pick or average the final value, with domain
    fit + freshness rules; produces our extended ``FieldEvidence``.
10. Cache write — positive or negative, same TTL window.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from datetime import date
from functools import lru_cache
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy.orm import Session

from venturescope.contracts.field_docs import ContributingSource
from venturescope.llm.client import LLMClient
from venturescope.llm.errors import LLMError, LLMInvalidOutputError, LLMTimeoutError
from venturescope.observability.logging import get_logger
from venturescope.planner.schema import BusinessIdea, FieldEvidence
from venturescope.search.cache import build_cache_key, lookup, store
from venturescope.search.config import SearchSettings
from venturescope.search.engine import GoogleAdkSearch
from venturescope.search.lightpanda import (
    LightpandaError,
    LightpandaTimeoutError,
)
from venturescope.search.lightpanda import (
    fetch as lightpanda_fetch,
)

log = get_logger(__name__)

# Tunables — chosen empirically in the eval notebook, not exposed as settings
# because they shape pipeline COST more than CORRECTNESS and the notebook
# values are well-validated against 20 golden cases.
PER_SOURCE_CAP = 8_000
HEAD_TIMEOUT_S = 5.0
LIGHTPANDA_TIMEOUT_S = 20.0
MAP_PARALLEL_WORKERS = 4
_OPAQUE_REDIRECT_HOST = "vertexaisearch.cloud.google.com"
_SYNTHESIS_URL = "https://gemini.google.com/synthesis"

Relevance = Literal["primary", "supporting", "off_topic", "no_data"]
Conf = Literal["low", "medium", "high"]
Aggregation = Literal["single", "average"]

SessionFactory = Callable[[], AbstractContextManager[Session]]


# ─── Internal Pydantic models ────────────────────────────────────────────────


class SourceExtractionRaw(BaseModel):
    """One source's extracted value, before FX. Soft validator fixes
    common LLM contradictions instead of raising."""

    source_url: str
    relevance: Relevance
    raw_value: float | None = Field(
        None,
        description=(
            "The number EXACTLY AS IN THE SOURCE. Do NOT convert percent ↔ "
            "fraction. '22%' → 22 (unit='%'); '0.22 conversion rate' → 0.22 "
            "(unit='fraction')."
        ),
    )
    raw_unit: str | None = None
    raw_currency: str | None = None
    raw_date: str | None = None
    confidence: Conf | None = None
    raw_quote: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _soft_consistency(self) -> SourceExtractionRaw:
        # Common LLM contradictions — fix silently rather than reject.
        if "gemini.google.com" in self.source_url and self.relevance == "primary":
            object.__setattr__(self, "relevance", "supporting")
        if self.raw_value is not None:
            if not self.raw_unit:
                object.__setattr__(self, "raw_unit", "unknown")
            if self.relevance in ("off_topic", "no_data"):
                object.__setattr__(self, "relevance", "supporting")
            if self.raw_currency is None and self.raw_unit:
                inferred = _infer_currency(self.raw_unit)
                if inferred:
                    object.__setattr__(self, "raw_currency", inferred)
        elif self.relevance == "primary":
            object.__setattr__(self, "relevance", "supporting")
        return self


class ConvertedValue(BaseModel):
    original_value: float
    original_currency: str
    target_currency: str
    converted_value: float
    fx_rate: float
    fx_rate_source: str


class SourceExtractionConverted(BaseModel):
    raw: SourceExtractionRaw
    converted: ConvertedValue | None = None

    @property
    def final_value(self) -> float | None:
        return self.converted.converted_value if self.converted else self.raw.raw_value


class _ReducedEvidence(BaseModel):
    """Strong-LLM reduce output. Translated to FieldEvidence before return."""

    value: float | None = None
    unit: str | None = None
    confidence: Conf = "low"
    primary_source_url: str | None = None
    primary_source_date: str | None = None
    primary_source_quote: str | None = None
    aggregation: Aggregation = "single"
    averaged_from_count: int = 1
    note: str = Field(...)


# ─── Currency inference (cheap rule-based) ───────────────────────────────────

_CURRENCY_FROM_UNIT = {
    "USD": "USD",
    "EUR": "EUR",
    "GBP": "GBP",
    "CAD": "CAD",
    "BRL": "BRL",
    "MXN": "MXN",
    "PLN": "PLN",
    "ILS": "ILS",
    "SGD": "SGD",
    "AUD": "AUD",
    "CHF": "CHF",
    "JPY": "JPY",
}


def _infer_currency(unit: str) -> str | None:
    u = unit.upper()
    for tok, iso in _CURRENCY_FROM_UNIT.items():
        if tok in u:
            return iso
    return None


# ─── Step 1 — HEAD-resolve ───────────────────────────────────────────────────


@lru_cache(maxsize=4096)
def _head_resolve(url: str) -> str | None:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=HEAD_TIMEOUT_S) as resp:  # noqa: S310
            return resp.geturl()
    except urllib.error.HTTPError as exc:
        return getattr(exc, "url", None) or url
    except Exception:  # noqa: BLE001 — best-effort resolve
        return None


def _resolve_grounding_urls(urls: list[str]) -> list[str]:
    out: list[str] = []
    for u in urls:
        if _OPAQUE_REDIRECT_HOST in u:
            real = _head_resolve(u)
            if real:
                out.append(real)
        else:
            out.append(u)
    # Dedupe while preserving order.
    seen: set[str] = set()
    result: list[str] = []
    for u in out:
        if u not in seen:
            seen.add(u)
            result.append(u)
    return result


# ─── Step 2 — fetch (lightpanda + trafilatura) ───────────────────────────────

_HTML_DATE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r'<meta[^>]+(?:property|name)=["\']'
        r"(?:article:published_time|article:modified_time|date|pubdate|"
        r'publish-date|DC\.date|datePublished)["\'][^>]*content=["\']([^"\']+)["\']',
        re.I,
    ),
    re.compile(
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]*(?:property|name)=["\']'
        r"(?:article:published_time|article:modified_time|date|pubdate|"
        r'publish-date|DC\.date|datePublished)["\']',
        re.I,
    ),
    re.compile(
        r'itemprop=["\']datePublished["\'][^>]*(?:content|datetime)=["\']([^"\']+)["\']',
        re.I,
    ),
    re.compile(r'<time[^>]+datetime=["\'](\d{4}-\d{2}[^"\']*)["\']', re.I),
]
_MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _extract_html_date(html: str) -> str | None:
    for pat in _HTML_DATE_PATTERNS:
        m = pat.search(html)
        if not m:
            continue
        raw = m.group(1).strip()
        ym = re.search(r"\b(\d{4})-(\d{2})\b", raw)
        if ym:
            year, mon_idx = int(ym.group(1)), int(ym.group(2))
            if 2000 <= year <= 2035 and 1 <= mon_idx <= 12:
                return f"{_MONTH_ABBR[mon_idx - 1]} {year}"
        y = re.search(r"\b(20\d{2})\b", raw)
        if y and 2000 <= int(y.group(1)) <= 2035:
            return y.group(1)
    return None


def _fetch_clean(url: str) -> tuple[str, str | None, str | None]:
    """Returns (content_markdown, html_date_or_None, error_or_None)."""
    try:
        html = lightpanda_fetch(url, dump="html", strip_mode=None, timeout_s=LIGHTPANDA_TIMEOUT_S)
    except (LightpandaTimeoutError, LightpandaError) as exc:
        log.warning("lightpanda fetch failed for %s: %s: %s", url, type(exc).__name__, exc)
        return "", None, f"lightpanda: {type(exc).__name__}"
    page_date = _extract_html_date(html)
    try:
        import trafilatura  # type: ignore[import-untyped]

        content = (
            trafilatura.extract(
                html, output_format="markdown", include_links=False, include_tables=True
            )
            or ""
        )
    except Exception as exc:  # noqa: BLE001 — trafilatura is broad
        return "", page_date, f"trafilatura: {type(exc).__name__}"
    return content, page_date, None


# ─── Step 3 — Map (weak LLM, parallel) ───────────────────────────────────────


def _build_map_prompt(
    *,
    field_doc: str,
    measurement_spec: str,
    target_currency: str,
    source_url: str,
    source_title: str,
    source_content: str,
    page_date: str | None,
) -> tuple[str, str]:
    system = """You extract a metric value from ONE source.

Find the number and mark it up carefully. Do NOT do FX conversion — that is a
separate step.

Rules:
- raw_value: the number EXACTLY AS IN THE SOURCE. "$702" → raw_value=702.
  Range "$100-$400" → midpoint=250.
- raw_unit: unit EXACTLY AS IN THE SOURCE ("USD", "USD/month", "%").
- raw_currency: ISO 4217 for money ("USD", "EUR"). Null only if value is
  non-monetary (%, units/month). Infer from symbols if needed
  ("$"→"USD", "€"→"EUR", "£"→"GBP", "C$"→"CAD", "R$"→"BRL", "zł"→"PLN").
- raw_date: source publication date. If "Page metadata date" is given below,
  use it (extracted from HTML before content truncation). Else infer from text.
- raw_quote: verbatim phrase containing the number.
- relevance: primary | supporting | off_topic | no_data.
- DO NOT INVENT. No figure → raw_value=null + relevance=supporting/no_data.

Monthly vs annual: if target field ends with "_monthly" and source gives an
annual figure, divide by 12; set raw_value = annual/12; note the conversion.

Definition match (CAC: signups ≠ paying customers; salary: net ≠ gross ≠ loaded).
SCOPE: per-company budgets (any "_monthly" OPEX, CAPEX, CAC, price_per_unit)
must come from sources describing ONE company. Industry / market / country
totals ("total digital advertising market in <country>", "sector revenue",
"all companies combined") are NOT per-company values — mark such hits as
relevance="off_topic" and explain in note.
TIER: provider-tier matters too (freelance / indie ≠ agency / enterprise);
quotes can differ 10-100× across tiers. The target business's tier is in the
"Business context" section. If the source describes a different tier, demote
to relevance="supporting" and note the tier mismatch.
If there is a mismatch — use relevance="supporting" or explain in note.

Return one SourceExtractionRaw."""

    date_hint = f"\nPage metadata date (from HTML, authoritative): {page_date}" if page_date else ""
    spec_hint = f"\nMeasurement scope: {measurement_spec}" if measurement_spec else ""
    user = f"""=== Target field ===
{field_doc}{spec_hint}
Target currency: {target_currency}

=== Source ===
URL:   {source_url}
Title: {source_title}{date_hint}

Content (up to {PER_SOURCE_CAP} chars):
{source_content[:PER_SOURCE_CAP]}

Return one SourceExtractionRaw."""
    return system, user


def _map_one(
    *,
    weak_llm: LLMClient,
    field_doc: str,
    measurement_spec: str,
    target_currency: str,
    source_url: str,
    source_title: str,
    source_content: str,
    page_date: str | None,
) -> SourceExtractionRaw | None:
    system, user = _build_map_prompt(
        field_doc=field_doc,
        measurement_spec=measurement_spec,
        target_currency=target_currency,
        source_url=source_url,
        source_title=source_title,
        source_content=source_content,
        page_date=page_date,
    )
    try:
        return weak_llm.structured(system, user, schema=SourceExtractionRaw, temperature=0.0)
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError) as exc:
        log.warning("map step failed for %s: %s" % (source_url, type(exc).__name__))  # noqa: UP031
        return None


def _map_all_parallel(
    sources: list[dict[str, Any]],
    *,
    weak_llm: LLMClient,
    field_doc: str,
    measurement_spec: str,
    target_currency: str,
) -> list[SourceExtractionRaw]:
    def one(s: dict[str, Any]) -> SourceExtractionRaw | None:
        if not s["content"]:
            return None
        return _map_one(
            weak_llm=weak_llm,
            field_doc=field_doc,
            measurement_spec=measurement_spec,
            target_currency=target_currency,
            source_url=s["url"],
            source_title=s["title"],
            source_content=s["content"],
            page_date=s.get("page_date"),
        )

    with ThreadPoolExecutor(max_workers=MAP_PARALLEL_WORKERS) as pool:
        return [r for r in pool.map(one, sources) if r is not None]


# ─── Step 4 — FX (LLM-based, in-process cache) ───────────────────────────────


class _FXRate(BaseModel):
    fx_rate: float = Field(..., description="1 from_currency = fx_rate * to_currency")
    rate_basis: str = Field(..., description="One-line description of the rate used")


def _fetch_fx_rate(weak_llm: LLMClient, from_currency: str, to_currency: str) -> tuple[float, str]:
    system = (
        "You are a currency converter. Return the current approximate exchange "
        "rate (2025–2026) between two ISO 4217 currencies. Be numeric and precise."
    )
    user = (
        f"Exchange rate: 1 {from_currency} = ? {to_currency}\n"
        "Return _FXRate with fx_rate and rate_basis."
    )
    try:
        res = weak_llm.structured(system, user, schema=_FXRate, temperature=0.0)
        return res.fx_rate, f"LLM: {res.rate_basis}"
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError) as exc:
        return 1.0, f"LLM failed ({type(exc).__name__}) — 1:1 fallback"


# Process-level FX cache. Key includes id(weak_llm) so test doubles don't
# poison the real cache. Eviction is incidental (lru_cache maxsize).
_fx_cache: dict[tuple[int, str, str], tuple[float, str]] = {}


def _convert_fx(
    weak_llm: LLMClient,
    value: float,
    *,
    from_currency: str,
    to_currency: str,
) -> ConvertedValue:
    fc, tc = from_currency.upper().strip(), to_currency.upper().strip()
    if fc == tc:
        return ConvertedValue(
            original_value=value,
            original_currency=fc,
            target_currency=tc,
            converted_value=value,
            fx_rate=1.0,
            fx_rate_source="1:1 (same currency)",
        )
    cache_key = (id(weak_llm), fc, tc)
    if cache_key in _fx_cache:
        rate, source = _fx_cache[cache_key]
    else:
        rate, source = _fetch_fx_rate(weak_llm, fc, tc)
        _fx_cache[cache_key] = (rate, source)
    return ConvertedValue(
        original_value=value,
        original_currency=fc,
        target_currency=tc,
        converted_value=round(value * rate, 2),
        fx_rate=round(rate, 4),
        fx_rate_source=source,
    )


def _apply_fx(
    extractions: list[SourceExtractionRaw],
    *,
    weak_llm: LLMClient,
    target_currency: str,
) -> list[SourceExtractionConverted]:
    out: list[SourceExtractionConverted] = []
    for r in extractions:
        if r.raw_value is None or r.raw_currency is None:
            out.append(SourceExtractionConverted(raw=r))
            continue
        if r.raw_currency.upper() == target_currency.upper():
            out.append(SourceExtractionConverted(raw=r))
            continue
        cv = _convert_fx(
            weak_llm, r.raw_value, from_currency=r.raw_currency, to_currency=target_currency
        )
        out.append(SourceExtractionConverted(raw=r, converted=cv))
    return out


# ─── Step 5 — Filter + synthesis gate ────────────────────────────────────────


def _filter(
    converted: list[SourceExtractionConverted],
) -> tuple[list[SourceExtractionConverted], list[SourceExtractionRaw]]:
    kept = [
        c
        for c in converted
        if c.raw.relevance in ("primary", "supporting") and c.raw.raw_value is not None
    ]
    dropped = [c.raw for c in converted if c not in kept]
    return kept, dropped


# ─── Step 6 — Reduce (strong LLM) ────────────────────────────────────────────


def _build_reduce_prompt(
    *,
    field_doc: str,
    measurement_spec: str,
    target_currency: str,
    idea_description: str,
    idea_location: str,
    idea_business_tier: str | None,
    kept: list[SourceExtractionConverted],
    dropped: list[SourceExtractionRaw],
) -> tuple[str, str]:
    system = f"""You select the final value from per-source extractions.
All values in the payload are ALREADY in {target_currency} (FX done by deterministic
code, or not needed). Do NOT recalculate.

Freshness: today is {date.today().strftime("%Y-%m-%d")}. Prefer more recent sources;
raw_date=null is not a penalty.

Domain fit (HARD): before rules below, check if each source's industry matches the
business below. Off-industry sources (e.g. photography blog cited for furniture
wages) are capped at relevance="supporting" regardless of their map label.

Scope fit (HARD): for per-company target fields (any "_monthly" OPEX, CAPEX, CAC,
price_per_unit), reject sources that report market-wide / industry-total /
country-aggregate numbers. Quotes like "total digital advertising market in
<country>", "sector revenue", "all companies combined", or any country-/sector-
level figure are NOT per-company values. Mark such items as relevance="off_topic"
in your decision and never pick them as primary. Prefer sources that quote a
single-company budget, price page, or per-firm benchmark.

Tier fit (HARD): provider-tier matters — freelance/indie quotes are 10-100×
cheaper than agency/enterprise quotes for the same scope. The target business's
tier is in the "Business context" section. If a source's quote tier (agency,
enterprise, managed service vs. freelance, marketplace, indie) does not match
the business tier, cap it at relevance="supporting" and prefer same-tier
sources as primary. When business tier is unknown, prefer the lower / freelance
end and note the assumption.

Off-tier is NOT a fallback (HARD): if EVERY primary candidate was demoted to
supporting specifically because of tier mismatch (not domain or scope), do NOT
promote an off-tier source back to primary by selection rule #4 below. Off-tier
quotes carry systematic 10-100× bias that "lean bias" picking a lower bound
cannot correct — the lower bound of an agency range is still agency pricing,
not freelance. In that case prefer value=null + note="no tier-matched source
found" so the planner falls back to the user instead of recording a biased
number as authoritative. Selection rule #4 only applies when sources were
demoted for domain or scope, not for tier.

Indie DIY baseline (HARD): when business tier is "indie" AND the target field
or measurement scope describes work a solo founder could plausibly do
themselves with off-the-shelf tools (MVP app development, web design, logo /
branding, landing-page copy, app-store listing assets, basic legal templates),
AND no same-tier (freelance/indie/marketplace) primary source remains after
tier-fit capping, return value=0 with confidence="medium" and
note="indie tier; founder builds in-house, cash cost ≈ tooling only — no
external quote needed". This matches realistic indie cash-out behavior and is
strictly preferred over selecting an off-tier (agency/enterprise) source.
For ongoing per-month services or hardware (hosting, payment fees, devices),
the DIY rule does NOT apply — those are real cash outflows even at indie tier.

Lean bias: among same-tier, same-domain, same-scope sources, prefer the LOWER
plausible value. When averaging, take the bottom-of-range when a range is
given. Do not pad results for safety. NOTE: lean bias never converts an
off-tier source into a same-tier one — see "Off-tier is NOT a fallback".

Selection rules:
1. primary > supporting (after domain-fit override).
2. ≥2 primary within ±20% → AVERAGE: aggregation="average", averaged_from_count=N,
   primary_source_url = the most-recently-dated one.
3. Exactly one primary → use it.
4. No primary after domain-fit → best supporting; note the limitation. Does
   NOT apply when the demotion reason was tier mismatch — see "Off-tier is
   NOT a fallback" and "Indie DIY baseline".
5. kept empty → value=null, confidence=low, explain.
6. Copy primary_source_date/primary_source_quote from the chosen source.
7. Note: which source, domain fit assessment, freshness, why. When tier-fit
   filtering removed every primary candidate, the note MUST explicitly state
   that fact so downstream code knows the value is either null or the DIY
   baseline, not a biased agency quote dressed as primary."""

    def item(c: SourceExtractionConverted) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "source_url": c.raw.source_url,
            "relevance": c.raw.relevance,
            "value_in_target": c.final_value,
            "target_currency": target_currency,
            "raw_value": c.raw.raw_value,
            "raw_currency": c.raw.raw_currency,
            "raw_unit": c.raw.raw_unit,
            "raw_date": c.raw.raw_date,
            "raw_confidence": c.raw.confidence,
            "raw_quote": c.raw.raw_quote,
            "raw_note": c.raw.note,
        }
        if c.converted is not None:
            rec["fx_applied"] = {
                "rate": c.converted.fx_rate,
                "rate_source": c.converted.fx_rate_source,
            }
        return rec

    payload = {
        "kept": [item(c) for c in kept],
        "dropped": [
            {"source_url": e.source_url, "relevance": e.relevance, "note": e.note} for e in dropped
        ],
    }
    spec_hint = f"\nMeasurement scope: {measurement_spec}" if measurement_spec else ""
    ctx = ""
    if idea_description or idea_location or idea_business_tier:
        ctx = "\n=== Business context ===\n"
        if idea_description:
            ctx += f"Idea: {idea_description}\n"
        if idea_location:
            ctx += f"Location: {idea_location}\n"
        if idea_business_tier:
            ctx += f"Business tier: {idea_business_tier}\n"

    user = f"""=== Target field ===
{field_doc}{spec_hint}
Target currency: {target_currency}
{ctx}
=== Per-source extractions (FX already applied where needed) ===
{json.dumps(payload, ensure_ascii=False, indent=2)}

Return one _ReducedEvidence."""
    return system, user


def _reduce(
    *,
    strong_llm: LLMClient,
    field_doc: str,
    measurement_spec: str,
    target_currency: str,
    idea_description: str,
    idea_location: str,
    idea_business_tier: str | None,
    kept: list[SourceExtractionConverted],
    dropped: list[SourceExtractionRaw],
) -> _ReducedEvidence | None:
    system, user = _build_reduce_prompt(
        field_doc=field_doc,
        measurement_spec=measurement_spec,
        target_currency=target_currency,
        idea_description=idea_description,
        idea_location=idea_location,
        idea_business_tier=idea_business_tier,
        kept=kept,
        dropped=dropped,
    )
    try:
        return strong_llm.structured(system, user, schema=_ReducedEvidence, temperature=0.0)
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError) as exc:
        log.warning("reduce step failed: %s" % type(exc).__name__)  # noqa: UP031
        return None


# ─── Translation: _ReducedEvidence + converted-sources → FieldEvidence ───────


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc or url
    except Exception:  # noqa: BLE001
        return url


def _to_field_evidence(
    reduced: _ReducedEvidence | None,
    converted: list[SourceExtractionConverted],
) -> FieldEvidence:
    contributing = [
        ContributingSource(
            url=c.raw.source_url,
            domain=_domain(c.raw.source_url),
            value=c.final_value,
            unit=c.raw.raw_unit,
            excerpt=c.raw.raw_quote,
            weight=1.0,
        )
        for c in converted
        if c.raw.raw_value is not None
    ]
    if reduced is None:
        return FieldEvidence(
            value=None,
            confidence="low",
            note="reduce step failed; no evidence",
            contributing_sources=contributing,
        )
    return FieldEvidence(
        value=reduced.value,
        unit=reduced.unit,
        confidence=reduced.confidence,
        source_url=reduced.primary_source_url,
        quote=reduced.primary_source_quote,
        aggregation=reduced.aggregation,
        averaged_from_count=reduced.averaged_from_count,
        note=reduced.note,
        contributing_sources=contributing,
    )


def _empty_evidence(note: str) -> FieldEvidence:
    return FieldEvidence(value=None, confidence="low", note=note)


# ─── Orchestrator ────────────────────────────────────────────────────────────


def execute_sub_search(
    query: str,
    measurement_spec: str,
    *,
    idea: BusinessIdea,
    settings: SearchSettings,
    adk: GoogleAdkSearch,
    weak_llm: LLMClient,
    strong_llm: LLMClient,
    field_doc: str,
    session_factory: SessionFactory | None = None,
) -> tuple[FieldEvidence, dict[str, Any]]:
    """Run one sub-search end-to-end.

    Always returns a ``FieldEvidence`` (its ``value`` may be ``None`` —
    the semantic "looked, no data" outcome). The second tuple element
    is a telemetry dict used by the caller (search agent) for logging.

    Upstream technical failures (ADK error, reduce LLM error) are
    recorded in telemetry but still produce a ``FieldEvidence`` with
    ``value=None`` and an explanatory note — the agent decides whether
    to retry the sub-query or move on.
    """
    cache_key = build_cache_key(
        query=query,
        measurement_spec=measurement_spec,
        location=idea.location,
        currency=idea.currency,
    )
    telemetry: dict[str, Any] = {
        "cache_key": cache_key,
        "cache_hit": False,
        "n_urls_grounded": 0,
        "n_urls_resolved": 0,
        "n_fetched": 0,
        "n_mapped": 0,
        "n_kept": 0,
        "synthesis_only": False,
        "error": None,
        # Audit trail — populated only on cache miss (the cache stores final
        # FieldEvidence with contributing_sources but not per-source filter trace).
        "grounded_urls": [],
        "resolved_urls": [],
        "fetched_urls": [],
        "dropped": [],
    }

    # 1. Cache check.
    if settings.enable_cache and session_factory is not None:
        with session_factory() as session:
            result = lookup(session, cache_key, max_age_days=settings.cache_ttl_days)
        if result.hit:
            telemetry["cache_hit"] = True
            return (
                result.evidence or _empty_evidence("cache: previous lookup found no data"),
                telemetry,
            )

    # 2. Grounded ADK call.
    try:
        grounded = adk.grounded_search(query, location=idea.location)
    except Exception as exc:  # noqa: BLE001
        telemetry["error"] = f"adk: {type(exc).__name__}: {exc}"
        return _empty_evidence(f"ADK call failed: {type(exc).__name__}"), telemetry

    raw_urls = [gu.url for gu in (grounded.grounding_urls or []) if gu.url]
    telemetry["n_urls_grounded"] = len(raw_urls)
    telemetry["grounded_urls"] = list(raw_urls)
    resolved_urls = _resolve_grounding_urls(raw_urls)
    telemetry["n_urls_resolved"] = len(resolved_urls)
    telemetry["resolved_urls"] = list(resolved_urls)

    # 3. Fetch top-K.
    fetched: list[dict[str, Any]] = []
    for url in resolved_urls[: settings.top_k]:
        content, page_date, err = _fetch_clean(url)
        fetched.append(
            {
                "url": url,
                "title": _domain(url),
                "content": content,
                "page_date": page_date,
                "fetch_error": err,
            }
        )
    telemetry["n_fetched"] = sum(1 for f in fetched if f["content"])
    telemetry["fetched_urls"] = [f["url"] for f in fetched if f["content"]]

    # 4. Sources = synthesis hit + fetched URLs.
    sources: list[dict[str, Any]] = [
        {
            "url": _SYNTHESIS_URL,
            "title": "Gemini grounded synthesis",
            "content": (grounded.text or "").strip(),
            "page_date": None,
        },
        *fetched,
    ]

    # 5. Map (weak LLM × N parallel).
    raw_extractions = _map_all_parallel(
        sources,
        weak_llm=weak_llm,
        field_doc=field_doc,
        measurement_spec=measurement_spec,
        target_currency=idea.currency,
    )
    telemetry["n_mapped"] = len(raw_extractions)

    # 6. FX convert.
    converted = _apply_fx(raw_extractions, weak_llm=weak_llm, target_currency=idea.currency)

    # 7. Filter.
    kept, dropped = _filter(converted)
    telemetry["n_kept"] = len(kept)
    telemetry["dropped"] = [
        {
            "url": d.source_url,
            "domain": _domain(d.source_url),
            "raw_value": d.raw_value,
            "raw_unit": d.raw_unit,
            "relevance": d.relevance,
            "note": d.note,
        }
        for d in dropped
    ]

    # 8. Synthesis gate.
    real_kept = [c for c in kept if "gemini.google.com" not in c.raw.source_url]
    if not real_kept:
        telemetry["synthesis_only"] = True
        # Actionable hint for the agent loop: synthesis-only commonly means the
        # query was too niche for the open web. Prefer ONE broader retry over
        # giving up — see "PROGRESSIVE BROADENING" in search/agent.py system
        # prompt. The agent reads this note and decides whether to broaden.
        evidence = FieldEvidence(
            value=None,
            confidence="low",
            note=(
                "No real sources kept — only AI synthesis available. "
                "Cannot produce a reliable estimate. "
                "HINT: query may be too niche; try ONE broader query "
                "(drop the most-specific qualifier — industry, tier, "
                "geography, or year — pick whichever is most narrowing) "
                "before falling back to user. Mark `finish.note` as "
                "'broadened from <original>' and cap confidence at 'medium'."
            ),
            contributing_sources=[
                ContributingSource(
                    url=c.raw.source_url,
                    domain=_domain(c.raw.source_url),
                    value=c.final_value,
                    unit=c.raw.raw_unit,
                    excerpt=c.raw.raw_quote,
                    weight=1.0,
                )
                for c in converted
                if c.raw.raw_value is not None
            ],
        )
        _maybe_store_cache(
            settings,
            session_factory,
            cache_key,
            query=query,
            measurement_spec=measurement_spec,
            location=idea.location,
            currency=idea.currency,
            evidence=evidence,
        )
        return evidence, telemetry

    # 9. Reduce (strong LLM).
    reduced = _reduce(
        strong_llm=strong_llm,
        field_doc=field_doc,
        measurement_spec=measurement_spec,
        target_currency=idea.currency,
        idea_description=idea.description,
        idea_location=idea.location,
        idea_business_tier=idea.business_tier,
        kept=kept,
        dropped=dropped,
    )

    # 10. Translate + cache.
    evidence = _to_field_evidence(reduced, converted)
    _maybe_store_cache(
        settings,
        session_factory,
        cache_key,
        query=query,
        measurement_spec=measurement_spec,
        location=idea.location,
        currency=idea.currency,
        evidence=evidence,
    )
    return evidence, telemetry


def _maybe_store_cache(
    settings: SearchSettings,
    session_factory: SessionFactory | None,
    cache_key: str,
    *,
    query: str,
    measurement_spec: str | None,
    location: str,
    currency: str,
    evidence: FieldEvidence,
) -> None:
    if not settings.enable_cache or session_factory is None:
        return
    # Cache the evidence even when value is None (negative cache);
    # ``store`` translates None-value evidence to NULL evidence_json.
    cache_payload: FieldEvidence | None = evidence if evidence.value is not None else None
    try:
        with session_factory() as session:
            store(
                session,
                cache_key,
                query=query,
                measurement_spec=measurement_spec,
                location=location,
                currency=currency,
                evidence=cache_payload,
            )
    except Exception as exc:  # noqa: BLE001 — cache write must never fail the lookup
        log.warning("cache write failed: %s" % type(exc).__name__)  # noqa: UP031


__all__ = ["execute_sub_search"]
