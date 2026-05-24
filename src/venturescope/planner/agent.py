from __future__ import annotations

import contextvars
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, cast

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationError

from venturescope.calculators import calculate_subscription_recurring
from venturescope.checkpoint_serde import build_serializer
from venturescope.config import get_settings as get_app_settings
from venturescope.contracts import BusinessDocument, CalculatorRunStatus, SourceType
from venturescope.contracts.profiles import FieldAcquisition
from venturescope.llm.client import LLMClient
from venturescope.llm.errors import LLMError, LLMInvalidOutputError, LLMTimeoutError
from venturescope.llm.factory import LLMOverrides, build_llm
from venturescope.observability.logging import get_logger
from venturescope.search.engine import ADK_SYNTHESIS_URL
from venturescope.search.events import ResearchEvent

from .acquisition import (
    acquisition_task_summary,
    actionable_missing_fields,
    attempt_key,
    component_prompt_context,
    compose_ready_fields,
    is_derived_field,
    merge_component_evidence,
    next_acquisition_task,
)
from .config import PlannerSettings, get_planner_settings
from .decompose import build_dynamic_recipes, generate_decomposition
from .prompts import (
    field_doc_for,
    observer_multi_component_prompt,
    observer_prompt,
    observer_user_answer_prompt,
    planner_prompt,
    reflector_prompt,
)
from .schema import (
    Attempt,
    BusinessIdea,
    FieldEvidence,
    PlannerDecision,
    SearchResult,
    State,
)
from .schema_adapter import (
    empty_schema_for_profile,
    field_source,
    is_planner_skipped_path,
    iter_schema_leaves,
    merge_evidence,
    missing_leaves,
    navigate_schema_path,
)

# Structured logs use ``log.bind(**fields).<level>(msg)`` (equivalent to the prior
# stdlib ``log.<level>(msg, extra={...})`` form). Message strings are preserved
# verbatim, including ``%s``-style placeholders, and pre-formatted with ``%`` so
# Loguru's ``str.format`` substitution does not consume them.
log = get_logger(__name__)

_MONETARY_LEAF_PATHS: frozenset[str] = frozenset(
    {
        "core.founding_capital",
        "core.capex_initial",
        "core.opex_salaries_monthly",
        "core.opex_rent_utilities_monthly",
        "customer_dynamics.acquisition_cost_per_customer",
        "revenue_streams[0].price_per_unit",
        "revenue_streams[0].variable_cost_per_unit",
    }
)


class _IterationEarlyExit:
    __slots__ = ("state",)

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state


@lru_cache(maxsize=1)
def _llm() -> LLMClient:
    app_settings = get_app_settings()
    planner_settings = get_planner_settings()
    return build_llm(
        app_settings,
        overrides=LLMOverrides(
            model=planner_settings.llm_model,
            timeout_s=planner_settings.llm_timeout_s,
        ),
    )


def _enter_iteration(state: State) -> State | _IterationEarlyExit:
    settings = get_planner_settings()
    iters = state["iterations"] + 1
    state["iterations"] = iters

    _emit(ResearchEvent(kind="plan_step", text=f"🧠 planning step {iters}", step=iters))

    if state.get("status") == "aborted":
        decision = PlannerDecision(action="finish", reasoning="Planner already aborted.")
        return _IterationEarlyExit({"decision": decision, "iterations": iters, "status": "aborted"})

    if iters > settings.max_iters:
        log.info("max_iters reached → finishing")
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Iteration cap {settings.max_iters} reached.",
        )
        return _IterationEarlyExit({"decision": decision, "iterations": iters, "status": "running"})

    return state


def _field_sources(
    schema_dict: dict[str, Any],
    recipes: Mapping[str, FieldAcquisition] | None = None,
    static_field_acquisition: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Map each leaf path to its prompt-visible source label.

    The profile's ``source_preference`` is the source of truth — when a recipe
    is available, derive a directional label from it so the planner LLM
    sees not just "which sources are allowed" but **which one is preferred**.

    Labels:

    * ``"web"`` — WEB-only field, planner MUST search.
    * ``"user"`` — USER-only field, planner MUST ask the user.
    * ``"web→user"`` — WEB preferred (search first; fall back to ask on failure).
    * ``"user→web"`` — USER preferred (ask first; search only on user uncertainty).

    Past behaviour collapsed both ordered cases to ``"either"``, which the
    planner LLM frequently misread as "ask the user is fine" — even for fields
    the profile explicitly wanted searched first. Preserving order fixes that.

    ``recipes`` only carries dynamic decompositions (composite parents).
    Direct fields with ``mode=="direct"`` live in ``static_field_acquisition``
    instead. Both are consulted so direct-mode source_preference (e.g. USER-only
    fields like ``revenue_streams[0].units_per_month_initial``) does not fall
    through to the path-based heuristic in :func:`field_source`, which would
    otherwise return ``"web"`` for any path containing the leaf token.
    """
    static = static_field_acquisition or {}
    sources: dict[str, str] = {}
    for path, _ in iter_schema_leaves(schema_dict):
        if is_planner_skipped_path(path):
            continue
        pref: list[SourceType] | None = None
        recipe = recipes.get(path) if recipes else None
        if recipe is not None and recipe.source_preference:
            pref = list(recipe.source_preference)
        else:
            raw_recipe = static.get(path)
            if isinstance(raw_recipe, FieldAcquisition):
                pref = list(raw_recipe.source_preference) if raw_recipe.source_preference else None
            elif isinstance(raw_recipe, Mapping):
                raw_pref = raw_recipe.get("source_preference")
                if isinstance(raw_pref, list) and raw_pref:
                    try:
                        pref = [SourceType(item) for item in raw_pref]
                    except (ValueError, TypeError):
                        pref = None
        if pref:
            has_web = SourceType.WEB in pref
            has_user = SourceType.USER in pref
            if has_web and has_user:
                # Preserve order: first entry wins as the preferred source.
                first = pref[0]
                sources[path] = "web→user" if first == SourceType.WEB else "user→web"
            elif has_web:
                sources[path] = "web"
            else:
                sources[path] = "user"
        else:
            sources[path] = field_source(path)
    return sources


_BLOCKED_PATH_RE = re.compile(r"(?P<path>[a-zA-Z_]\w*(?:\[\d+\])?(?:\.[a-zA-Z_]\w*(?:\[\d+\])?)+)")


# ADR-0005 §C: U+ref fields are user-decided but a market benchmark is shown
# alongside the question. The set is now declared per-profile via the
# ``show_market_benchmark`` flag on ``FieldAcquisition`` entries in the
# profile JSON (e.g. ``schema/profiles/subscription_recurring.json``).
# ``_field_has_market_benchmark`` checks that flag against the state's
# ``static_field_acquisition`` map at decision time.


def _field_has_market_benchmark(
    static_field_acquisition: Mapping[str, Any] | None,
    target_field: str | None,
) -> bool:
    if not target_field or not isinstance(static_field_acquisition, Mapping):
        return False
    recipe = static_field_acquisition.get(target_field)
    if isinstance(recipe, FieldAcquisition):
        return bool(recipe.show_market_benchmark)
    if isinstance(recipe, Mapping):
        return bool(recipe.get("show_market_benchmark"))
    return False


def _u_plus_ref_benchmark_query(target: str, idea: BusinessIdea) -> str:
    """Compose a one-shot benchmark-search query for a U+ref field."""
    business = idea.description.strip() or "this business"
    loc = idea.location
    curr = idea.currency
    if "price_per_unit" in target:
        return f"typical subscription price for {business} in {loc} priced in {curr}"
    if "organic_new_subscribers_per_month" in target:
        return f"typical monthly organic new-subscriber growth rate for {business} in {loc}"
    if "avg_salary_monthly" in target:
        return f"average monthly salary for {business} team in {loc} priced in {curr}"
    return f"market benchmark for {target} in {loc} priced in {curr}"


# Phrases that signal a hit's content is anti-info rather than a real
# market reference. When the first hit begins with one of these the
# benchmark text is useless and worse than no benchmark at all — the user
# sees "Market reference: specific data is not available..." which is
# anti-trust UX. We skip such hits and try the next one.
_ANTI_INFO_PREFIXES: tuple[str, ...] = (
    "i am unable",
    "i cannot",
    "i could not",
    "i was unable",
    "the provided url",
    "specific data",
    "while specific data",
    "no specific data",
    "no data was found",
    "data is not available",
    "information is not available",
    "the page is behind a paywall",
    "skip to main content",
    "skip to content",
)


# Navigation/chrome phrases stripped from the START of hit content before
# anti-info classification. Firecrawl tends to emit these at the very top.
_NAV_CHROME_PHRASES: tuple[str, ...] = (
    "skip to main content",
    "skip to content",
    "skip navigation",
    "menu",
)

# HTML tags (Firecrawl sometimes leaves ``<img class=...>`` inside link anchors).
_HTML_TAG_RE = re.compile(r"<[^>]+>")
# Markdown link/image syntax cleaners.
# Image links ``![alt](url)`` — drop entirely.
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
# Markdown links whose visible text is a known nav chrome phrase — drop the
# whole link, not just the URL part, so we don't leave a dangling "Skip to
# content" mid-sentence after URL stripping.
_MD_NAV_LINK_RE = re.compile(
    r"\[\s*(?:skip\s+to[\w \-]*|menu|home)\s*\]\([^)]+\)",
    flags=re.IGNORECASE,
)
# Markdown links whose visible text is empty / whitespace-only — drop them
# entirely, otherwise Streamlit renders them as bare URL anchors with no
# clickable label, which looks broken to the user.
_MD_EMPTY_LINK_RE = re.compile(r"\[\s*\]\([^)]+\)")
# Remaining markdown links ``[text](url)`` → keep ``text``.
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
# Firecrawl section separator.
_MD_SEPARATOR_RE = re.compile(r"\s---\s")
# Markdown headings (``# ``, ``## `` etc) and stray leading bullets (``- ``).
_MD_HEADING_RE = re.compile(r"(?:^|\s)#{1,6}\s+", flags=re.MULTILINE)
_MD_BULLET_RE = re.compile(r"(?:^|\n)\s*[-*]\s+", flags=re.MULTILINE)
# Masked numbers / paywalled data placeholders. Statista and similar gate
# their figures with sequences of ``*`` — content like "revenue of US$******m"
# or "grow annually by ****% (CAGR *********)" is anti-info even though it
# doesn't match any canonical "specific data is not available" prefix.
# Runs of length ≥4 are required to avoid false-positive on markdown emphasis
# like ``***word***`` (3-char runs).
_MASK_RUN_RE = re.compile(r"\*{4,}")


def _clean_hint_markup(content: str) -> str:
    """Strip nav chrome, markdown links/images, HTML tags, headings/bullets,
    and collapse whitespace."""
    text = _MD_IMAGE_RE.sub("", content)
    # Drop nav-chrome ("Skip to ...") and empty-anchor markdown links wholesale.
    text = _MD_NAV_LINK_RE.sub("", text)
    text = _MD_EMPTY_LINK_RE.sub("", text)
    # Strip raw HTML tags from inside markdown link anchors first, so links
    # like ``[<img class=foo>](https://...)`` collapse to ``[](https://...)``
    # which the empty-link sweep below then drops.
    text = _HTML_TAG_RE.sub("", text)
    text = _MD_EMPTY_LINK_RE.sub("", text)
    # Keep visible text from remaining markdown links.
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _MD_SEPARATOR_RE.sub(" ", text)
    # Drop markdown heading markers and stray bullets.
    text = _MD_HEADING_RE.sub(" ", text)
    text = _MD_BULLET_RE.sub(" ", text)
    text = text.strip()
    # Drop leading and trailing nav chrome phrases (case-insensitive); repeat
    # for stacked "Skip to main content Menu" preambles.
    for _ in range(3):
        lower = text.lower()
        matched = False
        for phrase in _NAV_CHROME_PHRASES:
            if lower.startswith(phrase):
                text = text[len(phrase) :].lstrip(" .,:;-—–\n\t").strip()
                matched = True
                break
            if lower.endswith(phrase):
                text = text[: len(text) - len(phrase)].rstrip(" .,:;-—–\n\t").strip()
                matched = True
                break
        if not matched:
            break
    # Collapse all whitespace (newlines, tabs, multi-space) to single spaces.
    text = " ".join(text.split())
    return text


def _has_masked_payload(content: str) -> bool:
    """True when the content contains multiple long ``*`` mask runs (Statista-
    style paywall obfuscation). Real Statista hits look like ``$******m``,
    ``****%``, ``CAGR *********`` — runs of length ≥4. A single run can be
    legitimate emphasis; ≥2 strongly signals the page hid all the numbers
    behind a paywall."""
    return len(_MASK_RUN_RE.findall(content)) >= 2


def _is_anti_info(content: str) -> bool:
    head = content.strip().lower()[:80]
    if any(head.startswith(prefix) for prefix in _ANTI_INFO_PREFIXES):
        return True
    return _has_masked_payload(content)


# Opaque Gemini grounding redirect URLs — useless to show the user since
# they expose only a short-lived token, not the underlying source.
_OPAQUE_URL_HOSTS: tuple[str, ...] = ("vertexaisearch.cloud.google.com",)


def _is_user_friendly_url(url: str) -> bool:
    if not url:
        return False
    return not any(host in url for host in _OPAQUE_URL_HOSTS)


def _fetch_u_plus_ref_benchmark(target: str, idea: BusinessIdea) -> tuple[str, list[str]] | None:
    """Run a one-shot benchmark search; return (hint_text, real_urls) or None.

    Returns None on any failure or when no usable benchmark content is found —
    the U+ref ask_user then falls back to a plain question without market
    reference. Logs a warning so the operator can see why a benchmark didn't
    appear.

    Filters two classes of noise:

    * anti-info hit content (``"specific data is not available..."``,
      ``"I am unable to extract..."`` — see ``_ANTI_INFO_PREFIXES``);
    * opaque Gemini grounding redirect URLs (``vertexaisearch.cloud.google.com``)
      which expose only a short-lived token rather than the underlying source.

    Disabled in fake-LLM mode: tests should not hit a real search backend.
    """
    if get_app_settings().fake_llm:
        return None
    query = _u_plus_ref_benchmark_query(target, idea)
    try:
        from venturescope.search.engine import GoogleAdkSearch

        grounded = GoogleAdkSearch().grounded_search(query, location=idea.location)
    except Exception as exc:  # noqa: BLE001
        log.warning(f"U+ref benchmark search failed for {target!r}: {type(exc).__name__}: {exc}")
        return None

    synthesis_text = (grounded.text or "").strip()
    if not synthesis_text and not grounded.grounding_urls:
        return None

    hint = ""
    if synthesis_text:
        cleaned = _clean_hint_markup(synthesis_text)
        if cleaned and not _is_anti_info(cleaned):
            hint = cleaned
    if hint and len(hint) > 280:
        # Truncate on a word boundary so the visible hint doesn't end
        # mid-token like "[Market Insight..." (Gemini synthesis blob).
        clipped = hint[:280].rsplit(" ", 1)[0]
        hint = (clipped or hint[:277]).rstrip(",.;-—–") + "..."

    synthesis_root = ADK_SYNTHESIS_URL.rstrip("/")
    urls: list[str] = []
    for grounding in grounded.grounding_urls or []:
        url = (grounding.url or "").strip()
        if not url or url.rstrip("/") == synthesis_root:
            continue
        if not _is_user_friendly_url(url):
            continue
        if url not in urls:
            urls.append(url)
        if len(urls) >= 3:
            break

    if not hint and not urls:
        log.bind(target_field=target).info(
            "U+ref benchmark dropped: no usable hint and no user-friendly URLs"
        )
        return None
    return hint, urls


def _evidence_observed_str(evidence: FieldEvidence) -> str:
    """Render evidence value+unit as a short user-facing string, or '' if not useful."""
    if evidence.value is None:
        return ""
    value_str = f"{evidence.value}"
    unit_str = (evidence.unit or "").strip()
    return f"{value_str} {unit_str}".strip()


def _evidence_domain(evidence: FieldEvidence) -> str | None:
    """Return the primary source domain for a piece of evidence, if any."""
    url = evidence.source_url or ""
    if not url and evidence.contributing_sources:
        url = evidence.contributing_sources[0].url or ""
    if not url:
        return None
    host = url.split("//", 1)[-1].split("/", 1)[0]
    return host or None


def _fetch_u_plus_ref_evidence(
    target: str,
    idea: BusinessIdea,
) -> FieldEvidence | None:
    """Run the structured search subagent for a U+ref field; return its FieldEvidence.

    Unlike the legacy :func:`_fetch_u_plus_ref_benchmark` (which returned a
    free-form Gemini synthesis snippet that we truncated to 280 chars), this
    returns the same ``FieldEvidence`` shape used for regular web-preferred
    fields — value, unit, confidence, source. The ask_user node then renders
    it via the unified "I found a tentative number, tap to confirm" prefill
    block instead of an inline "Market reference:" prose dump.

    Disabled in fake-LLM mode: tests should not hit a real search backend.
    Returns ``None`` on any failure or when the agent returned no usable value.
    """
    if get_app_settings().fake_llm:
        return None
    try:
        from venturescope.search import search_field
        from venturescope.ui.settings_panel import build_session_budget

        evidence, _telem = search_field(
            target_field=target,
            idea=idea,
            conversation_context=None,
            measurement_spec=None,
            budget=build_session_budget(),
            on_event=_emit,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning(f"U+ref structured search failed for {target!r}: {type(exc).__name__}: {exc}")
        return None
    if evidence is None or evidence.value is None:
        return None
    return evidence


def _first_blocked_field_without_recipe(
    errors: list[str],
    recipes: Mapping[str, FieldAcquisition],
) -> str | None:
    for error in errors:
        if "requires components" not in error:
            continue
        match = _BLOCKED_PATH_RE.search(error)
        if match:
            path = match.group("path")
            if path not in recipes:
                return path
    return None


_PATH_LAST_SEGMENT_RE = re.compile(r"(?P<name>[a-zA-Z_][a-zA-Z0-9_]*)(\[\d+\])?$")


def _short_field_name(target_field: str | None) -> str:
    """Return the last dotted segment of ``target_field`` with array indices stripped.

    ``"revenue_streams[0].price_per_unit"`` → ``"price_per_unit"``.
    """
    if not target_field:
        return ""
    last = target_field.split(".")[-1]
    match = _PATH_LAST_SEGMENT_RE.match(last)
    if match is None:
        return last
    return match.group("name")


def _attempts_for(
    state: State,
    field: str | None,
    component: str | None = None,
) -> list[Attempt]:
    if not field:
        return []
    return state["attempts"].get(attempt_key(field, component), [])


def _record(state_attempts: dict[str, list[Attempt]], field: str | None, attempt: Attempt) -> None:
    key = attempt_key(field, attempt.target_component) if field else "_global"
    state_attempts.setdefault(key, []).append(attempt)


def _decision_from_acquisition_task(task: Any) -> PlannerDecision:
    if task.action == "search":
        return PlannerDecision(
            action="search",
            target_field=task.target_field,
            target_component=task.target_component,
            search_query=task.query_or_question,
            reasoning=task.reasoning,
        )
    return PlannerDecision(
        action="ask_user",
        target_field=task.target_field,
        target_component=task.target_component,
        user_question=task.query_or_question,
        reasoning=task.reasoning,
    )


_CURRENCY_SYMBOLS = {
    "RUB": ["₽", "руб", "rub"],
    "USD": ["$", "usd"],
    "EUR": ["€", "eur"],
    "GBP": ["£", "gbp"],
    "KZT": ["₸", "kzt", "тенге"],
    "UAH": ["₴", "uah", "грн"],
    "PLN": ["zł", "pln"],
}


def _currency_mismatch(currency: str, field: str, evidence: FieldEvidence) -> bool:
    if field not in _MONETARY_LEAF_PATHS:
        return False
    haystack = " ".join(
        filter(None, [evidence.unit or "", evidence.note or "", evidence.source_url or ""])
    ).lower()
    if not haystack:
        return False
    expected_markers = _CURRENCY_SYMBOLS.get(currency.upper(), [currency.lower()])
    has_expected = any(m.lower() in haystack for m in expected_markers)
    foreign_markers: list[str] = []
    for code, markers in _CURRENCY_SYMBOLS.items():
        if code == currency.upper():
            continue
        foreign_markers.extend(m.lower() for m in markers)
    has_foreign = any(re.search(rf"(?<![a-z]){re.escape(m)}", haystack) for m in foreign_markers)
    if has_expected:
        return False
    return has_foreign


def _capex_value(schema_dict: dict[str, Any]) -> float | None:
    core = schema_dict.get("core") if isinstance(schema_dict, dict) else None
    if not isinstance(core, dict):
        return None
    capex = core.get("capex_initial")
    if isinstance(capex, dict):
        value = capex.get("value")
        if isinstance(value, int | float):
            return float(value)
    return None


def _capex_sanity(
    idea: BusinessIdea, schema_dict: dict[str, Any], field: str, evidence: FieldEvidence
) -> bool:
    if field != "core.opex_rent_utilities_monthly":
        return False
    if not isinstance(evidence.value, int | float):
        return False
    if evidence.value <= 0:
        return False
    capex = _capex_value(schema_dict)
    if capex is None:
        capex = idea.capex_budget_cap
    if capex is None or capex <= 0:
        return False
    return evidence.value > 10 * capex


def _profile_has_calculator(profile_name: str | None) -> bool:
    return profile_name == "subscription_recurring"


def _requires_components_paths(
    static_field_acquisition: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    """Profile paths that the planner should proactively decompose.

    Per ADR-0005, ``field_acquisition`` entries with ``mode=="direct"`` are
    aggregate-equivalent leaves (no component sum/weighted-average): they
    declare source_preference for the planner but do not need decomposition.
    Only entries with a composite ``mode`` are returned.
    """
    if not static_field_acquisition:
        return ()
    out: list[str] = []
    for path, recipe in static_field_acquisition.items():
        if isinstance(recipe, FieldAcquisition):
            mode = recipe.mode
        elif isinstance(recipe, Mapping):
            mode = recipe.get("mode", "component_sum")
        else:
            mode = "component_sum"
        if mode != "direct":
            out.append(path)
    return tuple(out)


def _proactive_decompositions(
    static_field_acquisition: Mapping[str, Any] | None,
    schema_dict: dict[str, Any],
    dynamic_decomps: dict[str, list[dict[str, Any]]],
    idea: BusinessIdea,
) -> dict[str, list[dict[str, Any]]]:
    """Ensure every requires-components path has a decomposition recipe before the
    planner can ask the user for the aggregate.

    Lookup order:
    1. Existing entry in ``dynamic_decomps`` (e.g. carried across a re-bootstrap).
    2. Components already attached to the schema leaf (preserved from a prior
       planner run that aborted) — reuse their keys/labels so values survive.
    3. Fresh LLM-generated decomposition.
    """
    needs_decomp: list[str] = []
    updated = dict(dynamic_decomps)
    for path in _requires_components_paths(static_field_acquisition):
        if path in updated:
            continue
        leaf = navigate_schema_path(schema_dict, path, create_missing=False)
        if leaf is not None and leaf.get("value") is not None:
            # Aggregate already filled (e.g. from search) — no decomposition needed.
            continue
        existing_specs = _specs_from_schema_components(leaf)
        if existing_specs:
            updated[path] = existing_specs
            continue
        needs_decomp.append(path)
    # Lazy: only one fresh LLM decomposition per plan tick. The first loop above
    # still does free reuse for every path; only LLM calls are rate-limited so the
    # decomposition checklist grows incrementally as the planner walks paths.
    for path in needs_decomp:
        specs = generate_decomposition(
            path,
            idea,
            _llm(),
            output_unit=_output_unit_for(static_field_acquisition, path),
        )
        # Store sentinel for empty too — иначе на след тике опять полезем спрашивать LLM.
        updated[path] = specs
        if specs:
            break
    return updated


def _output_unit_for(
    static_field_acquisition: Mapping[str, Any] | None,
    path: str,
) -> str | None:
    """ADR-0006 §D: единица агрегата нужна в prompt декомпозиции, чтобы LLM
    не плодил компоненты в чужой единице (15 % внутри EUR/sub/month)."""
    if not static_field_acquisition:
        return None
    raw = static_field_acquisition.get(path)
    if raw is None:
        return None
    unit = getattr(raw, "output_unit", None)
    if unit is None and isinstance(raw, Mapping):
        unit = raw.get("output_unit")
    return str(unit) if unit else None


def _specs_from_schema_components(
    leaf: Mapping[str, Any] | None,
) -> list[dict[str, Any]] | None:
    """Reconstruct decomposition specs from components already present on the leaf.

    When a previous planner run collected component values before aborting, the
    components survive on the BusinessDocument leaf. Reusing their keys/labels
    keeps any collected values matchable on the next run.
    """
    if not isinstance(leaf, Mapping):
        return None
    components = leaf.get("components")
    if not isinstance(components, list) or not components:
        return None
    specs: list[dict[str, Any]] = []
    for component in components:
        if not isinstance(component, Mapping):
            continue
        key = component.get("key")
        label_payload = component.get("label")
        if isinstance(label_payload, Mapping):
            label = label_payload.get("value")
        else:
            label = label_payload
        if not isinstance(key, str) or not isinstance(label, str) or not key or not label:
            continue
        specs.append({"key": key, "label": label, "web_query": None})
    return specs or None


def _subscription_calculation_status(schema_dict: dict[str, Any]) -> tuple[str | None, bool]:
    computed = schema_dict.get("computed") if isinstance(schema_dict, dict) else None
    if not isinstance(computed, Mapping):
        return None, False
    subscription = computed.get("subscription_recurring")
    if not isinstance(subscription, Mapping):
        return None, False
    status = subscription.get("status")
    status_text = str(status) if status is not None else None
    context = subscription.get("calculation_context")
    current = isinstance(context, Mapping) and context.get("input_revision") == schema_dict.get(
        "input_revision"
    )
    return status_text, current


def _successful_calculation_current(state: State) -> bool:
    status, current = _subscription_calculation_status(state["schema"])
    return status == CalculatorRunStatus.SUCCESS.value and current


def _calculation_attempt_limit_reached(state: State) -> bool:
    settings = get_planner_settings()
    return state.get("calculation_attempts", 0) >= settings.max_calculation_attempts


def _blocked_calculation_question(question: str) -> str:
    lowered = question.lower()
    if "tried to run" in lowered or "already attempted" in lowered:
        return question
    return (
        "I tried to run the subscription financial model, but it still needs more "
        f"information. {question}"
    )


def _adjust_calculation_decision(state: State, decision: PlannerDecision) -> PlannerDecision:
    profile_name = state.get("profile_name")
    if not _profile_has_calculator(profile_name):
        return decision

    if (
        state.get("last_calculation_status") == CalculatorRunStatus.BLOCKED.value
        and decision.action == "ask_user"
        and decision.user_question is not None
    ):
        return decision.model_copy(
            update={"user_question": _blocked_calculation_question(decision.user_question)}
        )

    if (
        state.get("last_calculation_status") == CalculatorRunStatus.BLOCKED.value
        and decision.action == "finish"
    ):
        return PlannerDecision(
            action="reflect",
            reasoning="Calculator was blocked; inspect missing inputs before finishing.",
        )

    if decision.action == "finish" and not _successful_calculation_current(state):
        if _calculation_attempt_limit_reached(state):
            return decision
        return PlannerDecision(
            action="calculate",
            reasoning="Run the deterministic calculator before finishing this profile.",
        )

    return decision


def _apply_calculator_policy(state: State, decision: PlannerDecision) -> PlannerDecision:
    """Pure-delegation wrapper; `decision_origin` gating is deferred to Stage 7."""

    return _adjust_calculation_decision(state, decision)


def _redirect_premature_ask_for_web_field(
    state: State,
    recipes: Mapping[str, FieldAcquisition],
    decision: PlannerDecision,
) -> PlannerDecision:
    """Force ``search`` when the LLM picks ``ask_user`` for a web-preferred field
    that has no prior search attempt.

    Small LLMs sometimes read ``source=web→user`` and reason about it as if it
    were ``source=user``, skipping the required first search. Catch that here
    and rewrite the decision to a templated search query built from the field's
    terminology and the idea's location/currency.
    """
    if (
        decision.action != "ask_user"
        or not decision.target_field
        or decision.target_field in (_REGION_FIELD, _CURRENCY_FIELD)
    ):
        return decision
    # ``recipes`` only contains DYNAMIC recipes (composite fields with a
    # decomposition). Direct fields like ``customer_dynamics.monthly_churn_rate``
    # live only in the raw static field_acquisition map from the profile JSON.
    # Look there for source preference.
    static_fa = state.get("static_field_acquisition") or {}
    raw_recipe = static_fa.get(decision.target_field) if isinstance(static_fa, Mapping) else None
    if not isinstance(raw_recipe, Mapping):
        return decision
    raw_pref = raw_recipe.get("source_preference")
    if not isinstance(raw_pref, list) or not raw_pref:
        return decision
    try:
        pref = [SourceType(item) for item in raw_pref]
    except (ValueError, TypeError):
        return decision
    if SourceType.WEB not in pref or pref[0] != SourceType.WEB:
        return decision
    prior_searches = [
        a
        for a in _attempts_for(state, decision.target_field, decision.target_component)
        if a.action == "search"
    ]
    if prior_searches:
        return decision

    leaf = decision.target_field.rsplit(".", 1)[-1].split("[")[0]
    terminology = state.get("terminology") or {}
    label = terminology.get(leaf, leaf.replace("_", " "))
    idea = state["idea"]
    business = (idea.description or "this business").strip()
    business_short = business if len(business) <= 100 else business[:97] + "..."
    query = f"{label} for {business_short} in {idea.location} priced in {idea.currency}"
    log.bind(
        **{
            "target_field": decision.target_field,
            "original_action": "ask_user",
            "forced_action": "search",
            "reason": "web-preferred field with no prior search attempt",
        }
    ).info(
        "decision.redirect ask_user→search for web-preferred field %s"  # noqa: UP031
        % decision.target_field
    )
    _emit(
        ResearchEvent(
            kind="info",
            text=(
                f"↪ {_short_field_name(decision.target_field)} is web-preferred"
                " — forcing search first"
            ),
            field=decision.target_field,
            field_label=_short_field_name(decision.target_field),
        )
    )
    return PlannerDecision(
        action="search",
        target_field=decision.target_field,
        target_component=decision.target_component,
        search_query=query,
        reasoning=(
            f"Field {decision.target_field} has source_preference starting with WEB and "
            "no prior search attempt — forcing a search before ask_user."
        ),
    )


def _redirect_derived_direct_decision(
    state: State,
    recipes: Mapping[str, FieldAcquisition],
    decision: PlannerDecision,
) -> PlannerDecision:
    target_field = decision.target_field
    if decision.action not in {"search", "ask_user"} or not target_field:
        return decision

    # LLM may hallucinate a component key for a composite field — drop it when it
    # doesn't match any real recipe component, so the next_acquisition_task
    # redirect below can pick a valid one. Без этого мерж после поиска падает с
    # "field acquisition recipe not found" или "Acquisition component not found".
    if decision.target_component is not None:
        recipe = recipes.get(target_field)
        valid = recipe is not None and any(
            c.key == decision.target_component for c in recipe.components
        )
        if valid:
            return decision
        decision = decision.model_copy(update={"target_component": None})

    if not is_derived_field(target_field, recipes):
        return decision

    settings = get_planner_settings()
    task = next_acquisition_task(
        recipes=recipes,
        schema_dict=state["schema"],
        attempts=state["attempts"],
        idea=state["idea"],
        last_calculation_errors=state.get("last_calculation_errors", []),
        max_attempts_per_field=settings.max_attempts_per_field,
        only_field=target_field,
    )
    if task is None:
        return PlannerDecision(
            action="reflect",
            reasoning=(
                f"{target_field} is component-derived; inspect component state before "
                "asking for the aggregate."
            ),
        )
    return _decision_from_acquisition_task(task)


def _normalize_decision(
    state: State,
    recipes: Mapping[str, FieldAcquisition],
    decision: PlannerDecision,
) -> PlannerDecision:
    """Compose the two LLM-decision redirects in their canonical order.

    Order is parity-sensitive: derived→direct redirect runs first so that any
    aggregate→component rewrite is in place before the premature-ask→search
    redirect inspects ``decision.target_field``.
    """
    decision = _redirect_derived_direct_decision(state, recipes, decision)
    decision = _redirect_premature_ask_for_web_field(state, recipes, decision)
    return decision


@dataclass
class _PreparedSchema:
    dynamic_decomps: dict[str, list[dict[str, Any]]]
    all_recipes: dict[str, FieldAcquisition]
    schema_dict: dict[str, Any]
    schema_changed: bool
    planning_state: State


def _prepare_schema(state: State) -> _PreparedSchema:
    dynamic_decomps: dict[str, list[dict[str, Any]]] = dict(
        state.get("dynamic_decompositions") or {}
    )
    # Proactively generate decompositions for known requires-components paths so
    # the planner never asks the user for the aggregate of a composite field.
    # Without this, the user is asked twice: once for the total, then again
    # broken into components after the calculator blocks.
    dynamic_decomps = _proactive_decompositions(
        state.get("static_field_acquisition") or {},
        state["schema"],
        dynamic_decomps,
        state["idea"],
    )
    all_recipes = build_dynamic_recipes(
        dynamic_decomps, state.get("static_field_acquisition") or {}
    )
    try:
        schema_dict = compose_ready_fields(
            state["schema"],
            all_recipes,
            expected_currency=state["idea"].currency,
        )
    except ValueError as exc:
        log.bind(**{"error_class": type(exc).__name__}).warning(
            "component composition failed: %s" % exc  # noqa: UP031
        )
        schema_dict = state["schema"]
    schema_changed = schema_dict != state["schema"]
    planning_state = cast(State, cast(object, {**state, "schema": schema_dict}))
    return _PreparedSchema(
        dynamic_decomps=dynamic_decomps,
        all_recipes=all_recipes,
        schema_dict=schema_dict,
        schema_changed=schema_changed,
        planning_state=planning_state,
    )


@dataclass
class _AcquisitionEarlyReturn:
    state_delta: dict[str, Any]


@dataclass
class _RetryEarlyReturn:
    state_delta: dict[str, Any]


def _apply_retry_policy(
    state: State,
    decision: PlannerDecision,
    *,
    recipes: Mapping[str, FieldAcquisition],
    settings: PlannerSettings,
    iters: int,
    schema_changed: bool,
    schema_dict: dict[str, Any],
    planning_state: State,
) -> PlannerDecision | _RetryEarlyReturn:
    """Apply per-field retry caps for search and ask_user actions.

    Mirrors HEAD ``plan_node`` retry-cap regions verbatim:

    * Search retry cap (action=="search"): when prior search attempts for the
      same ``(target_field, target_component)`` hit ``max_attempts_per_field``
      OR the new ``search_query`` duplicates a prior query, rewrite the
      decision. If ``target_component`` is set, fall through to the next
      acquisition task for that field (or ``reflect`` if none); otherwise
      switch to a direct ``ask_user``.
    * Ask-user retry cap (action=="ask_user"): when prior ask_user attempts hit
      the cap, rewrite to ``finish`` (carrying the cap reasoning), apply the
      calculator policy adjustment, log, and return an ``_RetryEarlyReturn``
      whose ``state_delta`` matches HEAD's aborted shape exactly.
    """
    if decision.action == "search" and decision.target_field:
        same = [
            a
            for a in _attempts_for(state, decision.target_field, decision.target_component)
            if a.action == "search"
        ]
        prior_queries = {a.query_or_question for a in same if a.query_or_question}
        duplicate = decision.search_query in prior_queries
        if len(same) >= settings.max_attempts_per_field or duplicate:
            reason = "duplicate query" if duplicate else f"cap {settings.max_attempts_per_field}"
            log.bind(
                **{
                    "target_field": decision.target_field,
                    "reason": reason,
                    "attempts": len(same),
                }
            ).info(
                "field %s search loop (%s, attempts=%d) → forcing ask_user"  # noqa: UP031
                % (decision.target_field, reason, len(same))
            )
            if decision.target_component:
                task = next_acquisition_task(
                    recipes=recipes,
                    schema_dict=schema_dict,
                    attempts=state["attempts"],
                    idea=state["idea"],
                    last_calculation_errors=state.get("last_calculation_errors", []),
                    max_attempts_per_field=settings.max_attempts_per_field,
                    only_field=decision.target_field,
                )
                decision = (
                    _decision_from_acquisition_task(task)
                    if task is not None
                    else PlannerDecision(action="reflect", reasoning="Search cap reached.")
                )
            else:
                decision = PlannerDecision(
                    action="ask_user",
                    target_field=decision.target_field,
                    user_question=(
                        f"I couldn't find reliable data for {decision.target_field}. "
                        "Could you provide a value (with units) based on your own assumptions?"
                    ),
                    reasoning="Per-field search cap reached.",
                )

    if decision.action == "ask_user" and decision.target_field:
        same = [
            a
            for a in _attempts_for(state, decision.target_field, decision.target_component)
            if a.action == "ask_user"
        ]
        if len(same) >= settings.max_attempts_per_field:
            log.bind(
                **{
                    "target_field": decision.target_field,
                    "attempts": len(same),
                }
            ).info(
                "field %s ask_user cap reached (attempts=%d) → finishing"  # noqa: UP031
                % (decision.target_field, len(same))
            )
            decision = PlannerDecision(
                action="finish",
                reasoning=(
                    f"Ask-user cap {settings.max_attempts_per_field} reached for "
                    f"{decision.target_field}."
                ),
            )
            decision = _adjust_calculation_decision(planning_state, decision)
            log.bind(
                **{
                    "iteration": iters,
                    "action": decision.action,
                    "reasoning": decision.reasoning,
                }
            ).info(f"[{iters}] plan → {decision.action} | {decision.reasoning}")
            out: dict[str, Any] = {
                "decision": decision,
                "iterations": iters,
                "status": "aborted",
            }
            if schema_changed:
                out["schema"] = schema_dict
            return _RetryEarlyReturn(state_delta=out)

    return decision


def _acquisition_decision(
    state: State,
    prepared: _PreparedSchema,
    settings: PlannerSettings,
    iters: int,
) -> _AcquisitionEarlyReturn | None:
    """Deterministic pre-LLM acquisition decision region.

    May mutate ``prepared.dynamic_decomps`` and ``prepared.all_recipes`` so that
    on-the-fly decomposition built for a blocked field propagates to the
    LLM-path fall-through when ``next_acquisition_task`` returns ``None`` for
    the blocked path.

    Returns ``_AcquisitionEarlyReturn`` with a state delta when an early
    deterministic return is warranted; otherwise ``None`` to continue to the
    LLM path.
    """
    schema_dict = prepared.schema_dict
    schema_changed = prepared.schema_changed
    planning_state = prepared.planning_state

    if (
        _profile_has_calculator(state.get("profile_name"))
        and state.get("calculation_attempts", 0) >= settings.max_calculation_attempts
        and state.get("last_calculation_status") in {CalculatorRunStatus.BLOCKED.value, "ERROR"}
    ):
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Calculation cap {settings.max_calculation_attempts} reached.",
        )
        out: dict[str, Any] = {"decision": decision, "iterations": iters, "status": "aborted"}
        if schema_changed:
            out["schema"] = schema_dict
        return _AcquisitionEarlyReturn(state_delta=out)

    if _profile_has_calculator(state.get("profile_name")) and _successful_calculation_current(
        planning_state
    ):
        decision = PlannerDecision(
            action="finish",
            reasoning="Deterministic calculator completed successfully.",
        )
        out = {"decision": decision, "iterations": iters, "status": "running"}
        if schema_changed:
            out["schema"] = schema_dict
        return _AcquisitionEarlyReturn(state_delta=out)

    acquisition_task = None
    if state.get("last_calculation_status") == CalculatorRunStatus.BLOCKED.value:
        acquisition_task = next_acquisition_task(
            recipes=prepared.all_recipes,
            schema_dict=schema_dict,
            attempts=state["attempts"],
            idea=state["idea"],
            last_calculation_errors=state.get("last_calculation_errors", []),
            max_attempts_per_field=settings.max_attempts_per_field,
        )
        if acquisition_task is None:
            # No static recipe covers the blocked field — try dynamic decomposition.
            blocked_path = _first_blocked_field_without_recipe(
                state.get("last_calculation_errors", []), prepared.all_recipes
            )
            if blocked_path and blocked_path not in prepared.dynamic_decomps:
                specs = generate_decomposition(
                    blocked_path,
                    state["idea"],
                    _llm(),
                    output_unit=_output_unit_for(
                        state.get("static_field_acquisition"), blocked_path
                    ),
                )
                # Store even empty specs as sentinel to prevent retrying on next iteration.
                prepared.dynamic_decomps = {
                    **prepared.dynamic_decomps,
                    blocked_path: specs or [],
                }
                if specs:
                    prepared.all_recipes = build_dynamic_recipes(
                        prepared.dynamic_decomps,
                        state.get("static_field_acquisition") or {},
                    )
            if blocked_path and blocked_path in prepared.dynamic_decomps:
                acquisition_task = next_acquisition_task(
                    recipes=prepared.all_recipes,
                    schema_dict=schema_dict,
                    attempts=state["attempts"],
                    idea=state["idea"],
                    last_calculation_errors=state.get("last_calculation_errors", []),
                    max_attempts_per_field=settings.max_attempts_per_field,
                    only_field=blocked_path,
                )

    if acquisition_task is not None:
        decision = _decision_from_acquisition_task(acquisition_task)
        decision = _adjust_calculation_decision(planning_state, decision)
        out = {"decision": decision, "iterations": iters, "status": "running"}
        if schema_changed:
            out["schema"] = schema_dict
        if prepared.dynamic_decomps != (state.get("dynamic_decompositions") or {}):
            out["dynamic_decompositions"] = prepared.dynamic_decomps
        return _AcquisitionEarlyReturn(state_delta=out)

    recipes = prepared.all_recipes

    auto_finish_ok = True
    for path, leaf in iter_schema_leaves(schema_dict):
        if is_planner_skipped_path(path):
            continue
        if is_derived_field(path, recipes):
            continue
        src = field_source(path)
        leaf_value = leaf.get("value") if isinstance(leaf, dict) else None
        if src in ("web", "either") and leaf_value is None:
            auto_finish_ok = False
            break
        if src == "user" and leaf_value is None and not state["attempts"].get(path):
            auto_finish_ok = False
            break

    missing = missing_leaves(schema_dict)
    actionable_missing = actionable_missing_fields(missing, recipes)
    open_acquisition_tasks = acquisition_task_summary(recipes, schema_dict)
    if not actionable_missing and open_acquisition_tasks:
        acquisition_task = next_acquisition_task(
            recipes=recipes,
            schema_dict=schema_dict,
            attempts=state["attempts"],
            idea=state["idea"],
            last_calculation_errors=state.get("last_calculation_errors", []),
            max_attempts_per_field=settings.max_attempts_per_field,
        )
        if acquisition_task is not None:
            decision = _decision_from_acquisition_task(acquisition_task)
            decision = _adjust_calculation_decision(planning_state, decision)
            out = {"decision": decision, "iterations": iters, "status": "running"}
            if schema_changed:
                out["schema"] = schema_dict
            return _AcquisitionEarlyReturn(state_delta=out)

    if auto_finish_ok and not actionable_missing and not open_acquisition_tasks:
        decision = PlannerDecision(
            action="finish",
            reasoning="All raw inputs collected.",
        )
        decision = _adjust_calculation_decision(planning_state, decision)
        out = {"decision": decision, "iterations": iters, "status": "running"}
        if schema_changed:
            out["schema"] = schema_dict
        return _AcquisitionEarlyReturn(state_delta=out)

    return None


def plan_node(state: State) -> State:
    settings = get_planner_settings()
    iters = state["iterations"]

    dynamic_decomps = dict(state.get("dynamic_decompositions") or {})
    all_recipes = build_dynamic_recipes(
        dynamic_decomps, state.get("static_field_acquisition") or {}
    )
    schema_dict = state["schema"]
    recipes = all_recipes
    actionable_missing = actionable_missing_fields(missing_leaves(schema_dict), recipes)
    open_acquisition_tasks = acquisition_task_summary(recipes, schema_dict)

    system, user = planner_prompt(
        idea=state["idea"],
        schema_dict=schema_dict,
        attempts=state["attempts"],
        notes=state["notes"],
        iterations=iters,
        max_iters=settings.max_iters,
        field_sources=_field_sources(
            schema_dict,
            recipes,
            static_field_acquisition=state.get("static_field_acquisition") or {},
        ),
        missing=actionable_missing,
        acquisition_tasks=open_acquisition_tasks,
        profile_name=state.get("profile_name", ""),
        terminology=state.get("terminology", {}),
        critical_parameters=state.get("critical_parameters", []),
        last_calculation_status=state.get("last_calculation_status"),
        last_calculation_errors=state.get("last_calculation_errors", []),
        composite_fields=list(
            _requires_components_paths(state.get("static_field_acquisition") or {})
        ),
    )

    try:
        decision = _llm().structured(system, user, schema=PlannerDecision, temperature=0.0)
        state["decision"] = decision
        state["decision_origin"] = "llm"
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"error_class": type(e).__name__}).warning(
            "planner structured-output failure: %s — finishing" % e  # noqa: UP031
        )
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Planner output invalid: {e}",
        )
        state["decision"] = decision
        state["decision_origin"] = "llm_error"

    # If LLM targeted a requires-components field without an existing decomposition,
    # generate one now so _redirect_derived_direct_decision can route to components.
    # Включаем сюда и случай с уже выставленным target_component: LLM мог придумать
    # ключ компонента, и без рецепта мерж после поиска падает с
    # "field acquisition recipe not found".
    if (
        decision.action in {"search", "ask_user"}
        and decision.target_field
        and decision.target_field
        in _requires_components_paths(state.get("static_field_acquisition") or {})
        and decision.target_field not in dynamic_decomps
    ):
        specs = generate_decomposition(
            decision.target_field,
            state["idea"],
            _llm(),
            output_unit=_output_unit_for(
                state.get("static_field_acquisition"), decision.target_field
            ),
        )
        # Store even empty specs as sentinel to prevent retrying on next iteration.
        dynamic_decomps = {**dynamic_decomps, decision.target_field: specs or []}

    state["dynamic_decompositions"] = dynamic_decomps
    return state


def decision_policy_node(state: State) -> State:
    decision_origin = state.get("decision_origin")
    assert decision_origin is not None
    decision = state.get("decision")
    assert decision is not None

    settings = get_planner_settings()
    iters = state["iterations"]
    dynamic_decomps = dict(state.get("dynamic_decompositions") or {})
    all_recipes = build_dynamic_recipes(
        dynamic_decomps, state.get("static_field_acquisition") or {}
    )
    schema_dict = state["schema"]
    schema_changed = False
    planning_state = state

    if decision_origin == "llm":
        decision = _normalize_decision(planning_state, all_recipes, decision)

    if decision_origin in {"deterministic", "llm"}:
        retry_result = _apply_retry_policy(
            state,
            decision,
            recipes=all_recipes,
            settings=settings,
            iters=iters,
            schema_changed=schema_changed,
            schema_dict=schema_dict,
            planning_state=planning_state,
        )
        if isinstance(retry_result, _RetryEarlyReturn):
            cast(dict[str, Any], cast(object, state)).update(retry_result.state_delta)
            return state
        decision = retry_result

    if decision_origin == "llm":
        decision = _apply_calculator_policy(planning_state, decision)

    state["decision"] = decision
    state["normalized_target"] = decision.target_field
    log.bind(
        **{
            "iteration": iters,
            "action": decision.action,
            "reasoning": decision.reasoning,
        }
    ).info("[%d] plan → %s | %s" % (iters, decision.action, decision.reasoning))  # noqa: UP031
    _emit_decision_event(decision)
    state["iterations"] = iters
    state["status"] = "running"
    return state


def _emit_decision_event(decision: PlannerDecision) -> None:
    """Push a human-friendly summary of the planner's next action to the UI."""
    target = _short_field_name(decision.target_field)
    component = decision.target_component
    target_label = f"{target}.{component}" if target and component else target

    def _decision(text: str, *, kind_override: str | None = None) -> ResearchEvent:
        return ResearchEvent(
            kind=cast("Any", kind_override) if kind_override else "decision",
            text=text,
            field=decision.target_field,
            field_label=target,
            target_component=component,
            action=decision.action,
            query=decision.search_query,
        )

    if decision.action == "search":
        if decision.search_query:
            _emit(_decision(f"→ search for «{_truncate(decision.search_query, 80)}»"))
        elif target_label:
            _emit(_decision(f"→ search for {target_label}"))
    elif decision.action == "ask_user":
        if target_label:
            _emit(_decision(f"→ asking you about {target_label}"))
    elif decision.action == "calculate":
        _emit(_decision("→ running calculator"))
    elif decision.action == "finish":
        _emit(_decision("✅ finishing turn", kind_override="turn_finished"))
    elif decision.action == "reflect":
        _emit(_decision("💭 reflecting on findings", kind_override="reflect"))


# Live progress emitter for the planner subgraph. Set by ``run_planner_step``
# so node functions (search, observe, plan) can push short status messages out
# to the surrounding UI in real time while a subgraph step is in flight.
# Default is a no-op so non-UI callers stay quiet.
#
# Two channels exist deliberately:
# - ``planner_event_emitter`` carries the legacy text-only line (used by the
#   live ``st.status`` label and by tests that assert on exact strings).
# - ``planner_structured_event_emitter`` carries the same event as a
#   :class:`ResearchEvent` with parsed fields (value, link, note, target_field).
#   The chat UI uses this channel to group events into per-parameter cards
#   and to feed the cumulative sidebar.
#
# Both are populated atomically by ``_emit(event)``; emission sites that don't
# have structured data fall back to ``_emit_event(text)`` directly.
planner_event_emitter: contextvars.ContextVar[Callable[[str], None] | None] = (
    contextvars.ContextVar("planner_event_emitter", default=None)
)
planner_structured_event_emitter: contextvars.ContextVar[Callable[[ResearchEvent], None] | None] = (
    contextvars.ContextVar("planner_structured_event_emitter", default=None)
)


def _emit_event(message: str) -> None:
    emitter = planner_event_emitter.get()
    if emitter is None:
        return
    try:
        emitter(message)
    except Exception:
        # Telemetry is best-effort — never let UI plumbing break the planner.
        pass


def _emit_structured(event: ResearchEvent) -> None:
    emitter = planner_structured_event_emitter.get()
    if emitter is None:
        return
    try:
        emitter(event)
    except Exception:
        pass


def _emit(event: ResearchEvent) -> None:
    """Push both text and structured payloads.

    Tests monkeypatch the module-level ``_emit_event`` to capture strings;
    that contract is preserved because ``_emit`` re-enters the module
    namespace (not a frozen ``from`` import) when calling it.
    """
    _emit_event(event.text)
    _emit_structured(event)


def _truncate(text: str, limit: int) -> str:
    if not text:
        return ""
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _evidence_provenance_lines(evidence: FieldEvidence) -> list[str]:
    """Lines that justify the chosen value: source attribution + quote + note.

    Emitted as user-facing events right after the ✓ confirmation. Keeps the
    surface tight (≤3 extra lines) so chat doesn't drown in attribution but the
    user can see WHY the agent picked this number and WHERE it came from.
    """
    lines: list[str] = []

    # Source attribution. Prefer contributing_sources (richer — has domains for
    # averaged values); fall back to a single source_url for legacy evidence.
    # Emit Markdown `[link](url)` next to the domain so the UI renders a
    # clickable link without bloating the line with the full URL.
    if evidence.contributing_sources:
        pairs: list[tuple[str, str]] = []
        seen: set[str] = set()
        for cs in evidence.contributing_sources:
            d = cs.domain.strip() if cs.domain else ""
            if d and d not in seen and cs.url:
                seen.add(d)
                pairs.append((d, cs.url))
            if len(pairs) >= 3:
                break
        if evidence.aggregation == "average" and evidence.averaged_from_count > 1:
            joined = (
                ", ".join(f"{d} [link]({u})" for d, u in pairs) if pairs else "multiple sources"
            )
            lines.append(f"📌 averaged from {evidence.averaged_from_count} sources: {joined}")
        elif pairs:
            d, u = pairs[0]
            lines.append(f"📌 source: {d} [link]({u})")
    elif evidence.source_url:
        domain = evidence.source_url.split("//", 1)[-1].split("/", 1)[0] or evidence.source_url
        lines.append(f"📌 source: {domain} [link]({evidence.source_url})")

    # Verbatim quote from the source — the strongest provenance signal.
    if evidence.quote:
        q = evidence.quote.strip().replace("\n", " ")
        lines.append(f"💬 «{_truncate(q, 200)}»")

    # The reducer's explanation of WHY this value was chosen (domain fit,
    # freshness, range agreement). Often duplicates the quote in spirit but
    # carries the methodology — keep both for transparency.
    if evidence.note:
        n = evidence.note.strip().replace("\n", " ")
        # Drop redundant "value=… UNIT" notes the legacy observer emitted —
        # the ✓ line already shows that, no need to repeat.
        if not n.lower().startswith("value="):
            lines.append(f"💡 {_truncate(n, 220)}")

    return lines


_REGION_FIELD = "core.region"
_CURRENCY_FIELD = "core.currency"
_CURRENCY_CODE_RE = re.compile(r"\b([A-Za-z]{3})\b")

_REGION_CURRENCY_SUGGESTIONS: dict[str, list[str]] = {
    "russia": ["RUB", "USD", "EUR"],
    "россия": ["RUB", "USD", "EUR"],
    "serbia": ["RSD", "EUR", "USD"],
    "сербия": ["RSD", "EUR", "USD"],
    "usa": ["USD", "EUR", "GBP"],
    "united states": ["USD", "EUR", "GBP"],
    "us": ["USD", "EUR", "GBP"],
    "kazakhstan": ["KZT", "USD", "RUB"],
    "казахстан": ["KZT", "USD", "RUB"],
    "ukraine": ["UAH", "EUR", "USD"],
    "украина": ["UAH", "EUR", "USD"],
    "poland": ["PLN", "EUR", "USD"],
    "польша": ["PLN", "EUR", "USD"],
    "uk": ["GBP", "EUR", "USD"],
    "united kingdom": ["GBP", "EUR", "USD"],
    "great britain": ["GBP", "EUR", "USD"],
    "belarus": ["BYN", "RUB", "USD"],
    "беларусь": ["BYN", "RUB", "USD"],
    "germany": ["EUR", "USD", "GBP"],
    "франция": ["EUR", "USD", "GBP"],
    "france": ["EUR", "USD", "GBP"],
    "spain": ["EUR", "USD", "GBP"],
    "italy": ["EUR", "USD", "GBP"],
    "china": ["CNY", "USD", "EUR"],
    "india": ["INR", "USD", "EUR"],
    "uae": ["AED", "USD", "EUR"],
    "turkey": ["TRY", "USD", "EUR"],
    "турция": ["TRY", "USD", "EUR"],
}


def _currency_suggestions_for(location: str | None) -> list[str]:
    """Pick currency suggestions ordered by relevance to the known region."""
    if location:
        key = location.strip().lower()
        if key in _REGION_CURRENCY_SUGGESTIONS:
            return list(_REGION_CURRENCY_SUGGESTIONS[key])
    return ["USD", "EUR", "RUB", "GBP"]


def _region_decision(state: State) -> PlannerDecision | None:
    if not _needs_region_question(state):
        return None
    return PlannerDecision(
        action="ask_user",
        target_field=_REGION_FIELD,
        user_question=(
            "Where is this business based? (Country or region — "
            "this anchors all the searches and currency defaults.)"
        ),
        reasoning="Confirm region before any value lookups so searches use the right market.",
        suggested_answers=[],
    )


def _currency_decision(state: State) -> PlannerDecision | None:
    if not _needs_currency_question(state):
        return None
    return PlannerDecision(
        action="ask_user",
        target_field=_CURRENCY_FIELD,
        user_question=(
            "What reporting currency should I use for this business? (e.g. USD, EUR, RUB)"
        ),
        reasoning="Confirm reporting currency before any value lookups.",
        suggested_answers=_currency_suggestions_for(state["idea"].location),
    )


def _needs_region_question(state: State) -> bool:
    """True when no region has been recorded yet and we have not exhausted retries."""
    schema_dict = state.get("schema") or {}
    core = schema_dict.get("core") if isinstance(schema_dict, dict) else None
    if isinstance(core, dict):
        param = core.get("region")
        if isinstance(param, dict) and param.get("value"):
            return False
    if len(state["attempts"].get(_REGION_FIELD, [])) >= 3:
        return False
    return True


def _handle_region_answer(state: State, answer: str, decision: PlannerDecision) -> dict[str, Any]:
    """Store the user's region answer on both ``idea.location`` and document core.region."""
    text = answer.strip()
    attempts = dict(state["attempts"])
    if not text:
        _record(
            attempts,
            _REGION_FIELD,
            Attempt(
                iteration=state["iterations"],
                action="ask_user",
                target_field=_REGION_FIELD,
                query_or_question=decision.user_question,
                outcome="no_data",
                note="empty answer",
            ),
        )
        return {"attempts": attempts, "last_user_answer": None}

    new_idea = state["idea"].model_copy(update={"location": text})
    schema_dict: dict[str, Any] = dict(state["schema"])
    core = dict(schema_dict.get("core") or {})
    region_param = dict(core.get("region") or {})
    region_param.update({"value": text, "source": "USER", "confidence": 1.0, "status": "FOUND"})
    core["region"] = region_param
    schema_dict["core"] = core

    _record(
        attempts,
        _REGION_FIELD,
        Attempt(
            iteration=state["iterations"],
            action="ask_user",
            target_field=_REGION_FIELD,
            query_or_question=decision.user_question,
            outcome="filled",
            note=f"value={text}",
        ),
    )
    return {
        "attempts": attempts,
        "schema": schema_dict,
        "idea": new_idea,
        "last_user_answer": None,
    }


def _needs_currency_question(state: State) -> bool:
    """True when no reporting currency has been recorded yet and we have not asked.

    Re-asks if a prior reply could not be parsed, up to a small retry cap so a
    confused user never blocks the planner indefinitely.
    """
    schema_dict = state.get("schema") or {}
    core = schema_dict.get("core") if isinstance(schema_dict, dict) else None
    if isinstance(core, dict):
        param = core.get("currency")
        if isinstance(param, dict) and param.get("value"):
            return False
    if len(state["attempts"].get(_CURRENCY_FIELD, [])) >= 3:
        return False
    return True


def _parse_currency_code(answer: str) -> str | None:
    """Parse an ISO 4217 code from a free-text user reply.

    Accepts a bare 3-letter code, a currency symbol (₽, $, €, ...), or a
    common name token ("dollars", "евро", "рублей"). Returns the uppercase
    ISO code or ``None`` if no match.
    """
    if not answer:
        return None
    text_lower = answer.strip().lower()
    for code, markers in _CURRENCY_SYMBOLS.items():
        for marker in markers:
            if marker.lower() and marker.lower() in text_lower:
                return code
    match = _CURRENCY_CODE_RE.search(answer.upper())
    if match:
        return match.group(1)
    return None


def _handle_currency_answer(state: State, answer: str, decision: PlannerDecision) -> dict[str, Any]:
    """Parse the user's currency answer; update both ``idea`` and document core.currency."""
    code = _parse_currency_code(answer)
    attempts = dict(state["attempts"])
    if code is None:
        _record(
            attempts,
            _CURRENCY_FIELD,
            Attempt(
                iteration=state["iterations"],
                action="ask_user",
                target_field=_CURRENCY_FIELD,
                query_or_question=decision.user_question,
                outcome="no_data",
                note=f"could not parse currency from {answer!r}",
            ),
        )
        return {"attempts": attempts, "last_user_answer": None}

    new_idea = state["idea"].model_copy(update={"currency": code})
    schema_dict: dict[str, Any] = dict(state["schema"])
    core = dict(schema_dict.get("core") or {})
    currency_param = dict(core.get("currency") or {})
    currency_param.update({"value": code, "source": "USER", "confidence": 1.0, "status": "FOUND"})
    core["currency"] = currency_param
    schema_dict["core"] = core

    _record(
        attempts,
        _CURRENCY_FIELD,
        Attempt(
            iteration=state["iterations"],
            action="ask_user",
            target_field=_CURRENCY_FIELD,
            query_or_question=decision.user_question,
            outcome="filled",
            note=f"value={code}",
        ),
    )
    return {
        "attempts": attempts,
        "schema": schema_dict,
        "idea": new_idea,
        "last_user_answer": None,
    }


_TIER_FIELD = "core.business_tier"
_TIER_VALUES: tuple[str, ...] = ("indie", "smb", "enterprise")
_TIER_KEYWORDS: dict[str, str] = {
    "indie": "indie",
    "solo": "indie",
    "founder": "indie",
    "mvp": "indie",
    "bootstrap": "indie",
    "freelance": "indie",
    "smb": "smb",
    "small business": "smb",
    "small team": "smb",
    "startup": "smb",
    "funded": "smb",
    "enterprise": "enterprise",
    "large": "enterprise",
    "corporate": "enterprise",
}


def _parse_business_tier(answer: str) -> str | None:
    """Map a free-text user answer to one of indie / smb / enterprise.

    Match by keyword presence rather than full-text equality so users can
    answer naturally ("solo founder", "small team", "2", "we're an SMB").
    Returns None when no token matches — caller records a no_data attempt and
    re-asks.
    """
    if not answer:
        return None
    haystack = answer.strip().lower()
    if not haystack:
        return None
    for token, tier in _TIER_KEYWORDS.items():
        if token in haystack:
            return tier
    return None


def _tier_decision(state: State) -> PlannerDecision | None:
    if not _needs_tier_question(state):
        return None
    return PlannerDecision(
        action="ask_user",
        target_field=_TIER_FIELD,
        user_question=(
            "What scale is this business operating at? "
            "Pick one: **indie** (solo founder / MVP / bootstrap), "
            "**smb** (small team / funded startup), or "
            "**enterprise** (mature company / large team). "
            "This calibrates the search for per-company benchmarks."
        ),
        reasoning=(
            "Confirm business tier before any market lookups so the search "
            "subagent picks freelance vs. agency vs. enterprise sources correctly."
        ),
        suggested_answers=["indie", "smb", "enterprise"],
    )


def _needs_tier_question(state: State) -> bool:
    """True when business_tier is not yet known and the user hasn't been asked enough times."""
    idea = state.get("idea")
    if idea is not None and getattr(idea, "business_tier", None) in _TIER_VALUES:
        return False
    if len(state["attempts"].get(_TIER_FIELD, [])) >= 3:
        return False
    return True


def _handle_tier_answer(state: State, answer: str, decision: PlannerDecision) -> dict[str, Any]:
    """Parse the user's tier answer and store it on the BusinessIdea."""
    tier = _parse_business_tier(answer)
    attempts = dict(state["attempts"])
    if tier is None:
        _record(
            attempts,
            _TIER_FIELD,
            Attempt(
                iteration=state["iterations"],
                action="ask_user",
                target_field=_TIER_FIELD,
                query_or_question=decision.user_question,
                outcome="no_data",
                note=f"could not parse tier from {answer!r}",
            ),
        )
        return {"attempts": attempts, "last_user_answer": None}

    new_idea = state["idea"].model_copy(update={"business_tier": tier})
    _record(
        attempts,
        _TIER_FIELD,
        Attempt(
            iteration=state["iterations"],
            action="ask_user",
            target_field=_TIER_FIELD,
            query_or_question=decision.user_question,
            outcome="filled",
            note=f"value={tier}",
        ),
    )
    return {
        "attempts": attempts,
        "idea": new_idea,
        "last_user_answer": None,
    }


def _filter_synthesis_urls(urls: Iterable[str]) -> list[str]:
    """Drop the Google ADK synthesis URL — it's not a real source."""
    return [u for u in urls if u and u.rstrip("/") != ADK_SYNTHESIS_URL.rstrip("/")][:3]


def _collect_source_urls(evidence: FieldEvidence, obs: SearchResult) -> list[str]:
    """Prefer real grounding/hit URLs; the ADK synthesis URL is never a real source.

    The observer can pick ``ADK_SYNTHESIS_URL`` (``gemini.google.com/``) as its
    ``evidence.source_url`` when the synthesis is the only hit it sees in the
    prompt — that URL is a placeholder, not a real source. Skip it everywhere
    and surface the backend's grounding URLs (set by Google ADK / genai even
    when ``crawl=False``) instead.
    """
    synthesis_root = ADK_SYNTHESIS_URL.rstrip("/")
    urls: list[str] = []
    if evidence.source_url and evidence.source_url.rstrip("/") != synthesis_root:
        urls.append(evidence.source_url)
    candidates: list[str] = [h.url for h in obs.hits if h.url]
    candidates.extend(obs.grounding_urls or [])
    for candidate in candidates:
        if candidate.rstrip("/") == synthesis_root:
            continue
        if candidate in urls:
            continue
        urls.append(candidate)
        if len(urls) >= 3:
            break
    return urls


def _build_search_conversation_context(state: State) -> str | None:
    """Stitch a short free-form context string for the search subagent.

    The search-agent prompt wraps this in ``=== USER CONVERSATION ===`` markers
    and treats it as DATA, not instructions. We deliberately keep this thin —
    the agent should rely on the canonical field_doc from contracts/, with the
    conversation context adding only what's specific to this dialog.

    Sources, in order: planner-level notes (most recent first), then the last
    user answer if there is one. Caps at ~3000 chars to keep the prompt small.
    """
    chunks: list[str] = []
    notes = state.get("notes") or []
    for note in reversed(notes[-5:]):
        if note:
            chunks.append(note.strip())
    last_answer = state.get("last_user_answer")
    if last_answer:
        chunks.append(f"User said: {last_answer.strip()}")
    if not chunks:
        return None
    joined = "\n".join(chunks)
    if len(joined) > 3000:
        joined = joined[:3000].rsplit(" ", 1)[0] + " …"
    return joined


def search_node(state: State) -> dict[str, Any]:
    """Run the search subagent for one field and merge evidence into state.

    Replaces the old single-LLM-observer flow: the agent now decides how to
    decompose the metric, runs sub-searches in parallel where independent,
    and can synthesise composite values via the ``compute`` tool. See
    ``docs/search-integration/plan.md`` for the failure-mode contract.
    """
    from venturescope.search import search_field
    from venturescope.ui.settings_panel import build_session_budget

    decision = state["decision"]
    assert decision and decision.target_field and decision.search_query
    target = decision.target_field
    attempt_target = state.get("normalized_target") or target

    # ``measurement_spec`` carries the planner's per-call narrowing — when we
    # are filling a specific component of a decomposed aggregate, surface that
    # to the agent so it does not search for the whole.
    measurement_spec: str | None = decision.target_component
    if decision.search_query and decision.search_query != target:
        # Original planner-proposed query becomes additional spec context. The
        # search-agent decides its own queries, but this hint helps disambiguate.
        hint = decision.search_query.strip()
        measurement_spec = f"{measurement_spec}; {hint}" if measurement_spec else hint

    _emit(
        ResearchEvent(
            kind="search_start",
            text=f"🔍 search subagent → {_short_field_name(target)}",
            field=target,
            field_label=_short_field_name(target),
            target_component=decision.target_component,
            query=decision.search_query,
        )
    )

    evidence, telem = search_field(
        target_field=target,
        idea=state["idea"],
        conversation_context=_build_search_conversation_context(state),
        measurement_spec=measurement_spec,
        budget=build_session_budget(),
        on_event=_emit,
    )

    log.bind(
        target_field=target,
        finish_reason=telem.finish_reason,
        n_tool_calls=telem.n_tool_calls,
        n_searches=telem.n_searches,
        n_searches_cached=telem.n_searches_cached,
        wall_s=telem.wall_s,
        error=telem.error,
    ).info("search subagent done")

    if evidence is None:
        # Technical failure (case B: budget exhausted, or C: upstream down).
        # Record an attempt so the planner can ask the user / try another field
        # and route back to plan via ``last_observation=None``.
        attempts = dict(state["attempts"])
        reason = telem.error or telem.finish_reason or "unknown"
        _record(
            attempts,
            attempt_target,
            Attempt(
                iteration=state["iterations"],
                action="search",
                target_field=attempt_target,
                target_component=decision.target_component,
                query_or_question=decision.search_query,
                outcome="no_data",
                note=f"search subagent failed: {reason}",
            ),
        )
        return {"attempts": attempts, "last_observation": None}

    # Cases A (value found) and D (value=None semantic no-data) — let the
    # shared merge primitive validate confidence / currency / capex-sanity
    # and write Attempt + schema patch accordingly. It also clears
    # ``last_observation`` so ``route_after_search`` routes back to plan
    # (skipping observe_node — the agent already extracted evidence).
    source_urls: list[str] = []
    if evidence.contributing_sources:
        source_urls.extend(cs.url for cs in evidence.contributing_sources if cs.url)
    elif evidence.source_url:
        source_urls.append(evidence.source_url)
    # Cap urls to keep Attempt payload small.
    source_urls = source_urls[:5]

    return _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="search",
        query_or_question=decision.search_query,
        target_component=decision.target_component,
        source_urls=source_urls,
        attempt_target=attempt_target,
    )


def calculate_node(state: State) -> dict[str, Any]:
    _emit(ResearchEvent(kind="calc_start", text="🧮 running financial calculator"))
    settings = get_planner_settings()
    attempts = state.get("calculation_attempts", 0) + 1
    if attempts > settings.max_calculation_attempts:
        return {
            "calculation_attempts": attempts,
            "last_calculation_status": "ERROR",
            "last_calculation_errors": ["calculator failed: attempt limit reached"],
            "status": "aborted",
        }

    if state.get("profile_name") != "subscription_recurring":
        return {
            "calculation_attempts": attempts,
            "last_calculation_status": "ERROR",
            "last_calculation_errors": [
                f"calculator failed: no calculator for profile {state.get('profile_name')!r}"
            ],
            "status": "aborted",
        }

    app_settings = get_app_settings()
    try:
        calculated = calculate_subscription_recurring(
            BusinessDocument.model_validate(state["schema"]),
            projection_months=app_settings.calculator_projection_months,
            monte_carlo_runs=app_settings.calculator_monte_carlo_runs,
            random_seed=app_settings.calculator_random_seed,
        )
    except Exception as exc:
        error_class = type(exc).__name__
        log.opt(exception=True).error("subscription calculator failed: %s" % error_class)  # noqa: UP031
        return {
            "calculation_attempts": attempts,
            "last_calculation_status": "ERROR",
            "last_calculation_errors": [f"calculator failed: {error_class}"],
            "status": "aborted",
        }

    computed = calculated.computed.subscription_recurring if calculated.computed else None
    status = computed.status.value if computed is not None else "ERROR"
    errors = list(computed.errors) if computed is not None else ["calculator produced no result"]
    return {
        "schema": calculated.model_dump(mode="json"),
        "calculation_attempts": attempts,
        "last_calculation_status": status,
        "last_calculation_errors": errors,
        "status": "running",
    }


def observe_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    obs = state["last_observation"]
    assert decision and decision.target_field and obs is not None
    target = decision.target_field
    field_doc = field_doc_for(target, state.get("terminology"))
    recipes = build_dynamic_recipes(
        dict(state.get("dynamic_decompositions") or {}),
        state.get("static_field_acquisition") or {},
    )
    component_context = component_prompt_context(recipes, target, decision.target_component)
    if component_context is not None:
        field_doc = f"{component_context} for {field_doc}"

    system, user = observer_prompt(
        idea=state["idea"],
        target_field=target,
        field_doc=field_doc,
        search_result=obs,
    )

    try:
        evidence: FieldEvidence = _llm().structured(
            system, user, schema=FieldEvidence, temperature=0.0
        )
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "observer parse failure: %s" % e  # noqa: UP031
        )
        attempts = dict(state["attempts"])
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action="search",
                target_field=target,
                target_component=decision.target_component,
                query_or_question=decision.search_query,
                outcome="no_data",
                note=f"observer parse error: {e}",
                source_urls=_filter_synthesis_urls(
                    [h.url for h in obs.hits if h.url] + list(obs.grounding_urls or [])
                ),
            ),
        )
        return {"attempts": attempts, "last_observation": None}

    return _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="search",
        query_or_question=decision.search_query,
        target_component=decision.target_component,
        source_urls=_collect_source_urls(evidence, obs),
        attempt_target=state.get("normalized_target") or target,
    )


class _ComponentValueExtraction(BaseModel):
    key: str
    value: float
    confidence: Literal["low", "medium", "high"] = "high"
    note: str | None = None


class _MultiComponentExtraction(BaseModel):
    components: list[_ComponentValueExtraction] = Field(default_factory=list)


def observe_user_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    answer = state["last_user_answer"]
    assert decision and decision.target_field and answer is not None
    target = decision.target_field

    _emit(
        ResearchEvent(
            kind="user_answer",
            text=f"📝 reading your answer for {_short_field_name(target) or target}",
            field=target,
            field_label=_short_field_name(target) or target,
        )
    )

    if target == _REGION_FIELD:
        return _handle_region_answer(state, answer, decision)
    if target == _CURRENCY_FIELD:
        return _handle_currency_answer(state, answer, decision)
    if target == _TIER_FIELD:
        return _handle_tier_answer(state, answer, decision)

    field_doc = field_doc_for(target, state.get("terminology"))
    recipes = build_dynamic_recipes(
        dict(state.get("dynamic_decompositions") or {}),
        state.get("static_field_acquisition") or {},
    )
    component_context = component_prompt_context(recipes, target, decision.target_component)
    field_doc_with_component = (
        f"{component_context} for {field_doc}" if component_context is not None else field_doc
    )

    # When the user is being asked about one component of a composite field, they
    # often answer for several components in one message ("social=200, search=200,
    # content=59"). Try a multi-component parse first; on success, apply every
    # extracted value in one go and skip the single-value fallback.
    multi_result = _maybe_apply_multi_component(state, decision, recipes, target, answer, field_doc)
    if multi_result is not None:
        return multi_result

    system, user = observer_user_answer_prompt(
        idea=state["idea"],
        target_field=target,
        field_doc=field_doc_with_component,
        user_answer=answer,
    )

    try:
        evidence: FieldEvidence = _llm().structured(
            system, user, schema=FieldEvidence, temperature=0.0
        )
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "user-answer parser failure: %s" % e  # noqa: UP031
        )
        attempts = dict(state["attempts"])
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action="ask_user",
                target_field=target,
                target_component=decision.target_component,
                query_or_question=decision.user_question,
                outcome="no_data",
                note=f"parse error: {e}",
            ),
        )
        return {"attempts": attempts, "last_user_answer": None}

    return _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="ask_user",
        query_or_question=decision.user_question,
        clear_user_answer=True,
        target_component=decision.target_component,
        attempt_target=state.get("normalized_target") or target,
    )


def _maybe_apply_multi_component(
    state: State,
    decision: PlannerDecision,
    recipes: Mapping[str, Any],
    target: str,
    answer: str,
    field_doc: str,
) -> dict[str, Any] | None:
    recipe = recipes.get(target)
    if recipe is None:
        return None
    components = list(getattr(recipe, "components", []) or [])
    if len(components) < 2:
        return None
    # Don't try multi-parse for very short numeric-looking answers; the user
    # almost certainly meant only the asked component.
    stripped = answer.strip()
    if len(stripped) <= 6 and all(ch.isdigit() or ch in ".,- " for ch in stripped):
        return None

    component_pairs = [(c.key, c.label) for c in components]
    system, user = observer_multi_component_prompt(
        idea=state["idea"],
        target_field=target,
        field_doc=field_doc,
        user_answer=answer,
        components=component_pairs,
    )
    try:
        extraction: _MultiComponentExtraction = _llm().structured(
            system, user, schema=_MultiComponentExtraction, temperature=0.0
        )
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "multi-component parser failure: %s" % e  # noqa: UP031
        )
        return None

    valid_keys = {c.key for c in components}
    extracted = [e for e in extraction.components if e.key in valid_keys]
    # Fall back to single-value parsing unless the user gave us at least two
    # mappable values — anything less is what the single-value path handles.
    if len(extracted) < 2:
        return None

    accumulated_state = cast(State, cast(object, dict(state)))
    last_out: dict[str, Any] = {}
    for entry in extracted:
        evidence = FieldEvidence(
            value=entry.value,
            unit=None,
            source=SourceType.USER,
            confidence=entry.confidence,
            note=entry.note,
        )
        out = _merge_evidence_into_state(
            accumulated_state,
            target,
            evidence,
            source_action="ask_user",
            query_or_question=decision.user_question,
            clear_user_answer=True,
            target_component=entry.key,
        )
        if "schema" in out:
            accumulated_state["schema"] = out["schema"]
        accumulated_state["attempts"] = out.get("attempts", accumulated_state["attempts"])
        last_out = out

    # Carry over the final schema/attempts; clear last_user_answer once.
    final: dict[str, Any] = {
        "attempts": accumulated_state["attempts"],
        "last_user_answer": None,
    }
    if "schema" in accumulated_state and accumulated_state["schema"] is not state["schema"]:
        final["schema"] = accumulated_state["schema"]
    elif "schema" in last_out:
        final["schema"] = last_out["schema"]
    return final


def _merge_evidence_into_state(
    state: State,
    target: str,
    evidence: FieldEvidence,
    *,
    source_action: Literal["search", "ask_user"],
    query_or_question: str | None,
    clear_user_answer: bool = False,
    target_component: str | None = None,
    source_urls: list[str] | None = None,
    attempt_target: str | None = None,
) -> dict[str, Any]:
    idea = state["idea"]
    attempts = dict(state["attempts"])
    schema_dict = state["schema"]
    out: dict[str, object] = {"attempts": attempts}
    urls = list(source_urls or [])
    attempt_field = attempt_target or target

    if clear_user_answer:
        out["last_user_answer"] = None
    else:
        out["last_observation"] = None

    rejected_reason: str | None = None
    if evidence.confidence == "low":
        rejected_reason = "low confidence"
    elif _currency_mismatch(idea.currency, target, evidence):
        rejected_reason = f"currency mismatch (expected {idea.currency})"
    elif _capex_sanity(idea, schema_dict, target, evidence):
        rejected_reason = "opex_rent_utilities_monthly implausibly large vs capex_initial"

    if rejected_reason:
        # Only include the observer's value in the note when it's actually
        # meaningful. Observer emits ``0`` as the "no data" sentinel, so
        # surfacing it as ``observed value=0 EUR`` is misleading.
        value_str = ""
        try:
            numeric = float(evidence.value) if evidence.value is not None else 0.0
        except (TypeError, ValueError):
            numeric = 0.0
        if numeric != 0.0:
            value_str = f"{evidence.value} {evidence.unit or ''}".strip()
        rejected_note = (
            f"{rejected_reason}; observed value={value_str}" if value_str else rejected_reason
        )
        if evidence.source_url and evidence.source_url not in urls:
            urls = [evidence.source_url, *urls]
        _record(
            attempts,
            attempt_field,
            Attempt(
                iteration=state["iterations"],
                action=source_action,
                target_field=attempt_field,
                target_component=target_component,
                query_or_question=query_or_question,
                outcome="low_confidence" if evidence.confidence == "low" else "no_data",
                note=rejected_note,
                source_urls=urls,
            ),
        )
        log.bind(**{"target_field": target, "rejected_reason": rejected_reason}).info(
            "validate ✗ %s rejected: %s" % (target, rejected_reason)  # noqa: UP031
        )
        _emit(
            ResearchEvent(
                kind="rejected",
                text=f"✗ {_short_field_name(target)} rejected ({rejected_reason})",
                field=target,
                field_label=_short_field_name(target),
                target_component=target_component,
                rejected_reason=rejected_reason,
                value=evidence.value if isinstance(evidence.value, int | float) else None,
                unit=evidence.unit,
                confidence=str(evidence.confidence) if evidence.confidence else None,
            )
        )
        return out

    try:
        if target_component is not None:
            all_recipes = build_dynamic_recipes(
                dict(state.get("dynamic_decompositions") or {}),
                state.get("static_field_acquisition") or {},
            )
            recipe = all_recipes.get(target)
            if recipe is None:
                raise KeyError(f"field acquisition recipe not found: {target}")
            new_schema = merge_component_evidence(
                schema_dict,
                target,
                target_component,
                recipe,
                evidence,
                expected_currency=idea.currency,
                source_urls=urls,
            )
        else:
            new_schema = merge_evidence(
                schema_dict,
                target,
                evidence,
                expected_currency=idea.currency,
                source_urls=urls,
            )
    except (KeyError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "merge_evidence failed for %s: %s" % (target, e)  # noqa: UP031
        )
        _record(
            attempts,
            attempt_field,
            Attempt(
                iteration=state["iterations"],
                action=source_action,
                target_field=attempt_field,
                target_component=target_component,
                query_or_question=query_or_question,
                outcome="no_data",
                note=f"merge error: {e}",
                source_urls=urls,
            ),
        )
        return out

    _record(
        attempts,
        attempt_field,
        Attempt(
            iteration=state["iterations"],
            action=source_action,
            target_field=attempt_field,
            target_component=target_component,
            query_or_question=query_or_question,
            outcome="filled",
            note=f"value={evidence.value} {evidence.unit or ''}".strip(),
            source_urls=urls,
        ),
    )
    log.bind(
        **{
            "target_field": target,
            "value": evidence.value,
            "unit": evidence.unit or "",
            "confidence": evidence.confidence,
            "source_url": evidence.source_url or "user",
        }
    ).info(
        "validate ✓ %s = %s %s (conf=%s, src=%s)"  # noqa: UP031
        % (
            target,
            evidence.value,
            evidence.unit or "",
            evidence.confidence,
            evidence.source_url or "user",
        )
    )
    value_text = f"{evidence.value}".strip()
    if evidence.unit:
        value_text = f"{value_text} {evidence.unit}"
    primary_url: str | None = evidence.source_url
    primary_domain: str | None = None
    if evidence.contributing_sources:
        first = next(
            (cs for cs in evidence.contributing_sources if cs.url),
            None,
        )
        if first is not None:
            primary_url = first.url
            primary_domain = first.domain or None
    if primary_url and primary_domain is None:
        primary_domain = primary_url.split("//", 1)[-1].split("/", 1)[0] or primary_url
    _emit(
        ResearchEvent(
            kind="accepted",
            text=f"✓ {_short_field_name(target)} = {value_text} (conf={evidence.confidence})",
            field=target,
            field_label=_short_field_name(target),
            target_component=target_component,
            value=evidence.value if isinstance(evidence.value, int | float) else None,
            unit=evidence.unit,
            confidence=str(evidence.confidence) if evidence.confidence else None,
            source_url=primary_url,
            domain=primary_domain,
            note=evidence.quote or evidence.note,
        )
    )
    for line in _evidence_provenance_lines(evidence):
        _emit(
            ResearchEvent(
                kind="provenance",
                text=line,
                field=target,
                field_label=_short_field_name(target),
            )
        )
    out["schema"] = new_schema
    return out


def reflect_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    schema_dict = state["schema"]
    recipes = build_dynamic_recipes(
        dict(state.get("dynamic_decompositions") or {}),
        state.get("static_field_acquisition") or {},
    )
    system, user = reflector_prompt(
        idea=state["idea"],
        schema_dict=schema_dict,
        attempts=state["attempts"],
        iterations=state["iterations"],
        max_iters=settings.max_iters,
        missing=actionable_missing_fields(missing_leaves(schema_dict), recipes),
    )
    try:
        text = _llm().complete(system, user, temperature=0.2).strip()
    except LLMError as e:
        log.bind(**{"error_class": type(e).__name__}).warning(
            "reflector failure: %s" % e  # noqa: UP031
        )
        text = "(reflection skipped due to LLM error)"
    notes = [*state["notes"], text]
    attempts = dict(state["attempts"])
    _record(
        attempts,
        None,
        Attempt(
            iteration=state["iterations"],
            action="reflect",
            target_field=None,
            query_or_question=None,
            outcome="noted",
            note=text[:120],
        ),
    )
    log.bind(**{"reflection": text[:120]}).info("reflect → %s" % text[:120])  # noqa: UP031
    return {"notes": notes, "attempts": attempts}


def ask_user_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    assert decision and decision.user_question and decision.target_field

    question = decision.user_question
    suggested_answers = list(decision.suggested_answers)

    # ADR-0005 §C: U+ref fields are user-decided but a market benchmark is shown
    # alongside the question. Previously the benchmark was a free-form Gemini
    # synthesis snippet truncated to 280 chars (often mid-sentence — see the
    # legacy ``_fetch_u_plus_ref_benchmark`` path). Now we use the structured
    # search subagent to get a concrete value+unit+source and render it via the
    # same "I found a tentative number, tap to confirm" UI as low-confidence
    # findings — one consistent prefill format across the planner.
    if _field_has_market_benchmark(state.get("static_field_acquisition"), decision.target_field):
        evidence = _fetch_u_plus_ref_evidence(decision.target_field, state["idea"])
        if evidence is not None:
            observed = _evidence_observed_str(evidence)
            if observed:
                domain = _evidence_domain(evidence)
                hint_line = f"- ≈ **{observed}**" + (f" from {domain}" if domain else "")
                preamble = (
                    "**I found a tentative number, but for this field you decide.** "
                    "Tap to confirm, or type your own (include the unit):"
                )
                question = f"{question}\n\n{preamble}\n{hint_line}"
                if observed not in suggested_answers:
                    suggested_answers.append(observed)
                log.bind(
                    **{
                        "target_field": decision.target_field,
                        "observed": observed,
                        "confidence": evidence.confidence,
                    }
                ).info(
                    "U+ref structured prefill attached for %s"  # noqa: UP031
                    % decision.target_field
                )

    payload = {
        "field": decision.target_field,
        "component": decision.target_component,
        "question": question,
        "reasoning": decision.reasoning,
        "suggested_answers": suggested_answers,
    }
    answer = interrupt(payload)
    return {"last_user_answer": str(answer)}


def finish_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    if state.get("status") == "aborted":
        return {"status": "aborted"}
    recipes = build_dynamic_recipes(
        dict(state.get("dynamic_decompositions") or {}),
        state.get("static_field_acquisition") or {},
    )
    missing = actionable_missing_fields(missing_leaves(state["schema"]), recipes)
    open_tasks = acquisition_task_summary(recipes, state["schema"])
    if state["iterations"] >= settings.max_iters and (missing or open_tasks):
        return {"status": "aborted"}
    return {"status": "done"}


def dispatch(state: State) -> Literal["search", "ask_user", "reflect", "calculate", "finish"]:
    decision = state["decision"]
    assert decision is not None
    return decision.action


def route_after_search(state: State) -> str:
    if state.get("last_observation") is None:
        return "plan"
    return "observe"


def tick_node(state: State) -> State:
    state["decision_origin"] = None
    result = _enter_iteration(state)
    if isinstance(result, _IterationEarlyExit):
        early_state = dict(result.state)
        early_state["decision_origin"] = None
        return cast(State, cast(object, early_state))
    result["decision"] = None
    return result


def tick_route(state: State) -> Literal["finish", "bootstrap_gate"]:
    decision = state.get("decision")
    if decision is not None and decision.action == "finish":
        return "finish"
    return "bootstrap_gate"


def bootstrap_gate_node(state: State) -> State:
    region_decision = _region_decision(state)
    if region_decision is not None:
        state["decision"] = region_decision
        return state
    currency_decision = _currency_decision(state)
    if currency_decision is not None:
        state["decision"] = currency_decision
        return state
    tier_decision = _tier_decision(state)
    if tier_decision is not None:
        state["decision"] = tier_decision
        return state
    return state


def bootstrap_route(state: State) -> Literal["ask_user", "prepare_context"]:
    if state.get("decision") is not None:
        return "ask_user"
    return "prepare_context"


def prepare_context_node(state: State) -> State:
    """Apply proactive decompositions, build dynamic recipes, and compose ready
    fields into the planner schema.

    Semantics-identical extraction of the schema-prep region that previously
    sat at the top of ``plan_node``. The prepared context values
    (``dynamic_decomps``, ``all_recipes``, ``schema_dict``, ``schema_changed``,
    ``planning_state``) are reached by writing the post-composition schema and
    proactive decompositions back into the existing State keys; downstream
    nodes (currently ``plan_node``) rebuild the helper bundle from state.

    Does not make finish/acquisition decisions; those live in
    ``_acquisition_decision`` / the future ``acquisition_gate`` node.
    """
    result = _prepare_schema(state)
    state["schema"] = result.schema_dict
    state["dynamic_decompositions"] = result.dynamic_decomps
    return state


def prepare_context_route(state: State) -> Literal["finish", "acquisition_gate"]:
    """Pure router: finish if a deterministic finish decision is already on
    state, otherwise advance toward the planner (placeholder target until
    Stage 5 introduces ``acquisition_gate``).

    Side-effect free: no state mutation, no event emission.
    """
    decision = state.get("decision")
    if decision is not None and decision.action == "finish":
        return "finish"
    return "acquisition_gate"


def acquisition_gate_node(state: State) -> State:
    settings = get_planner_settings()
    dynamic_decomps = dict(state.get("dynamic_decompositions") or {})
    all_recipes = build_dynamic_recipes(
        dynamic_decomps, state.get("static_field_acquisition") or {}
    )
    prepared = _PreparedSchema(
        dynamic_decomps=dynamic_decomps,
        all_recipes=all_recipes,
        schema_dict=state["schema"],
        schema_changed=False,
        planning_state=state,
    )

    result = _acquisition_decision(state, prepared, settings, state["iterations"])
    if isinstance(result, _AcquisitionEarlyReturn):
        cast(dict[str, Any], cast(object, state)).update(result.state_delta)
        if state.get("decision") is not None:
            state["decision_origin"] = "deterministic"
        return state
    state["decision"] = None
    return state


def acquisition_route(state: State) -> Literal["decision_policy", "llm_plan"]:
    if state.get("decision") is not None:
        return "decision_policy"
    return "llm_plan"


def _build_state_graph() -> Any:
    builder = StateGraph(State)
    builder.add_node("tick", tick_node)
    builder.add_node("bootstrap_gate", bootstrap_gate_node)
    builder.add_node("prepare_context", prepare_context_node)
    builder.add_node("acquisition_gate", acquisition_gate_node)
    builder.add_node("llm_plan", plan_node)
    builder.add_node("decision_policy", decision_policy_node)
    builder.add_node("search", search_node)
    builder.add_node("observe", observe_node)
    builder.add_node("calculate", calculate_node)
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("observe_user", observe_user_node)
    builder.add_node("reflect", reflect_node)
    builder.add_node("finish", finish_node)

    builder.add_edge(START, "tick")
    builder.add_conditional_edges(
        "tick",
        tick_route,
        {
            "finish": "finish",
            "bootstrap_gate": "bootstrap_gate",
        },
    )
    builder.add_conditional_edges(
        "bootstrap_gate",
        bootstrap_route,
        {
            "ask_user": "ask_user",
            "prepare_context": "prepare_context",
        },
    )
    builder.add_conditional_edges(
        "prepare_context",
        prepare_context_route,
        {
            "finish": "finish",
            "acquisition_gate": "acquisition_gate",
        },
    )
    builder.add_conditional_edges(
        "acquisition_gate",
        acquisition_route,
        {
            "decision_policy": "decision_policy",
            "llm_plan": "llm_plan",
        },
    )
    builder.add_edge("llm_plan", "decision_policy")
    builder.add_conditional_edges(
        "decision_policy",
        dispatch,
        {
            "search": "search",
            "reflect": "reflect",
            "ask_user": "ask_user",
            "calculate": "calculate",
            "finish": "finish",
        },
    )
    builder.add_conditional_edges(
        "search",
        route_after_search,
        {
            "observe": "observe",
            "plan": "tick",
        },
    )
    builder.add_edge("observe", "tick")
    builder.add_edge("calculate", "tick")
    builder.add_edge("ask_user", "observe_user")
    builder.add_edge("observe_user", "tick")
    builder.add_edge("reflect", "tick")
    builder.add_edge("finish", END)
    return builder


def build_planner_graph(checkpointer: Any) -> Any:
    return _build_state_graph().compile(checkpointer=checkpointer)


def compile_graph() -> Any:
    return build_planner_graph(MemorySaver(serde=build_serializer()))


def initial_state(
    idea: BusinessIdea,
    profile: Mapping[str, Any] | None = None,
    prior_schema: Mapping[str, Any] | None = None,
    prior_dynamic_decompositions: Mapping[str, list[dict[str, Any]]] | None = None,
) -> State:
    profile_dict = dict(profile) if profile else {}
    if prior_schema is not None:
        schema_dict = BusinessDocument.model_validate(prior_schema).model_dump(mode="json")
    else:
        schema_dict = empty_schema_for_profile(
            profile_dict, currency=idea.currency, region=idea.location
        )
    profile_name = str(profile_dict.get("name", "")) if profile_dict else ""
    terminology_raw = profile_dict.get("terminology") if profile_dict else None
    terminology = (
        {str(k): str(v) for k, v in terminology_raw.items()}
        if isinstance(terminology_raw, dict)
        else {}
    )
    critical_raw = profile_dict.get("critical_parameters") if profile_dict else None
    critical_parameters = [str(p) for p in critical_raw] if isinstance(critical_raw, list) else []
    static_field_acquisition_raw = profile_dict.get("field_acquisition") if profile_dict else None
    static_field_acquisition: dict[str, dict[str, Any]] = (
        {str(k): dict(v) for k, v in static_field_acquisition_raw.items() if isinstance(v, Mapping)}
        if isinstance(static_field_acquisition_raw, Mapping)
        else {}
    )
    decomps: dict[str, list[dict[str, Any]]] = (
        {k: list(v) for k, v in prior_dynamic_decompositions.items()}
        if prior_dynamic_decompositions
        else {}
    )
    return State(
        idea=idea,
        schema=schema_dict,
        profile_name=profile_name,
        terminology=terminology,
        critical_parameters=critical_parameters,
        static_field_acquisition=static_field_acquisition,
        dynamic_decompositions=decomps,
        decision=None,
        last_observation=None,
        last_user_answer=None,
        notes=[],
        attempts={},
        calculation_attempts=0,
        last_calculation_status=None,
        last_calculation_errors=[],
        iterations=0,
        status="running",
    )


__all__ = [
    "build_planner_graph",
    "compile_graph",
    "initial_state",
    "Command",
    "SearchResult",
]
