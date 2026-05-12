"""Refine the planner's proposed web-search query into a clean phrase.

The base planner agent (``plan_node``) emits ``PlannerDecision.search_query``
as part of a multi-purpose structured call. In production this query often
echoes the multi-line business idea verbatim — including answers the user
gave to earlier router questions — and that pollution kills search quality:
the backend (Google ADK / Gemini grounding) returns either nothing or hits
that simply say "this URL does not match the prompt".

This module wraps a focused, dedicated LLM call whose only job is to take
the planner's intent and produce a single tight search query string.

Quality tricks applied:

* explicit bad/good few-shot examples drawn from observed failures
  (conversation history concatenation, duplicated phrases, missing
  geo/currency anchors);
* hard constraints (single line, ≤ ~25 words, no quotes, no conversational
  fillers, must mention location, must mention the currency code for
  monetary fields);
* prior-attempt awareness — if a previous query for the same field already
  failed, the LLM is asked to rephrase rather than repeat;
* defensive post-processing: collapse whitespace and newlines, strip
  wrapping quotes / labels like "Search query:", reject empty output and
  fall back to the planner's original query.
"""

from __future__ import annotations

from collections.abc import Iterable

from venturescope.llm.client import LLMClient
from venturescope.llm.errors import LLMError, LLMInvalidOutputError, LLMTimeoutError
from venturescope.observability.logging import get_logger

from .schema import BusinessIdea

log = get_logger(__name__)

_MAX_WORDS = 25


_MONETARY_HINTS = (
    "cost",
    "price",
    "salary",
    "capex",
    "opex",
    "spend",
    "revenue",
    "fee",
    "acquisition_cost",
)


def _looks_monetary(target_field: str, target_field_short: str) -> bool:
    # Only inspect the leaf field name to avoid false positives from container
    # paths like ``revenue_streams[0].units_per_month_initial`` (which is a
    # unit count, not a monetary value, despite the parent containing "revenue").
    haystack = target_field_short.lower()
    return any(hint in haystack for hint in _MONETARY_HINTS)


def _clean_output(raw: str) -> str:
    """Normalise an LLM-emitted query: single line, no labels, no quotes."""
    text = raw.strip()
    # Drop common label prefixes like "Search query:" or "Query —"
    for sep in (":", "—", "-"):
        head, _, tail = text.partition(sep)
        if head.lower().strip() in {"search query", "query", "q", "search"}:
            text = tail.strip()
            break
    # Strip wrapping quotes
    if len(text) >= 2 and text[0] in "\"'`" and text[-1] in "\"'`":
        text = text[1:-1].strip()
    # Collapse all whitespace (incl. newlines/tabs) to single spaces
    text = " ".join(text.split())
    return text


_PROMPT_FEW_SHOT = """\
EXAMPLES — bad vs good (do NOT copy verbatim, learn the pattern):

BAD: "typical monthly organic new-subscriber growth rate for Monthly coffee \
delivery subscription for office teams\\n\\nAny office team\\n\\nMonthly \
subscription fee\\n\\nYes, use this profile in serbia"
GOOD: "monthly organic new subscriber rate office coffee subscription Serbia"

BAD: "customer acquisition cost (idea: a saas tool — yes use this profile) USD"
GOOD: "B2B SaaS customer acquisition cost benchmark USD"

BAD: "rent and utilities cost for the business in serbia priced in EUR EUR EUR"
GOOD: "monthly office rent and utilities cost Belgrade Serbia EUR"
"""


def build_query_builder_prompts(
    *,
    idea: BusinessIdea,
    target_field: str,
    target_field_short: str,
    target_component: str | None,
    proposed_query: str,
    prior_queries: Iterable[str],
) -> tuple[str, str]:
    """Render system + user prompts for the query-builder LLM call.

    Exposed for testing.
    """
    monetary = _looks_monetary(target_field, target_field_short)
    currency_clause = (
        f"- Include the currency code '{idea.currency}' (this is a monetary field).\n"
        if monetary
        else ""
    )

    system = (
        "You are a search-query optimizer. Given a business context and a "
        "research target, you output ONE clean web search query string — "
        "nothing else.\n\n"
        "Hard constraints:\n"
        "- Output ONLY the query text. No preamble, no quotes, no labels, "
        "no newlines.\n"
        f"- Single line, at most {_MAX_WORDS} words.\n"
        f"- Include the location '{idea.location}'.\n"
        f"{currency_clause}"
        "- Use search-engine style keywords, not full sentences.\n"
        "- Do NOT include any free-form user answers (e.g. 'yes use this "
        "profile', 'any office team'). Strip those.\n"
        "- Do NOT include newlines, escape sequences, parentheses with "
        "meta-comments, or quoted phrases.\n"
        "- Do NOT repeat words or currency codes.\n"
        "\n"
        f"{_PROMPT_FEW_SHOT}"
    )

    prior_lines = "\n".join(f"  - {q}" for q in prior_queries if q)
    prior_block = (
        f"\nPrevious queries already attempted for this field (do NOT repeat them; "
        f"try a different angle / synonyms):\n{prior_lines}\n"
        if prior_lines
        else ""
    )

    component_clause = (
        f"\nThis search targets component '{target_component}' of the field above.\n"
        if target_component
        else ""
    )

    user = (
        f"Business idea (one short pitch, may be noisy): {idea.description}\n"
        f"Location: {idea.location}\n"
        f"Reporting currency: {idea.currency}\n"
        f"Research target field: {target_field} ({target_field_short})\n"
        f"{component_clause}"
        f"Planner's draft query (often noisy — rewrite it cleanly): "
        f"{proposed_query}\n"
        f"{prior_block}\n"
        "Return the single clean search query now."
    )

    return system, user


def refine_search_query(
    *,
    llm: LLMClient,
    idea: BusinessIdea,
    target_field: str,
    target_field_short: str,
    target_component: str | None,
    proposed_query: str,
    prior_queries: Iterable[str] = (),
) -> str:
    """Return a clean single-line search query for the given research target.

    Falls back to ``proposed_query`` on LLM failure or empty output.
    """
    prior_list = [q for q in prior_queries if q]
    system, user = build_query_builder_prompts(
        idea=idea,
        target_field=target_field,
        target_field_short=target_field_short,
        target_component=target_component,
        proposed_query=proposed_query,
        prior_queries=prior_list,
    )

    try:
        raw = llm.complete(system, user, temperature=0.1)
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError) as exc:
        log.bind(error_class=type(exc).__name__).warning(
            "query_builder LLM failure: %s — falling back to planner query" % exc  # noqa: UP031
        )
        return _clean_output(proposed_query) or proposed_query.strip()

    cleaned = _clean_output(raw)
    if not cleaned:
        log.warning("query_builder produced empty output — falling back to planner query")
        return _clean_output(proposed_query) or proposed_query.strip()

    # Truncate to ~MAX_WORDS to enforce the constraint even if the LLM ignored it.
    words = cleaned.split()
    if len(words) > _MAX_WORDS:
        cleaned = " ".join(words[:_MAX_WORDS])

    return cleaned
