from __future__ import annotations

import json
from typing import Any

from .schema import Attempt, BusinessIdea, SearchResult

_PATH_TO_TERMINOLOGY_KEY: dict[str, str] = {
    "revenue_streams[0].price_per_unit": "price_per_unit",
    "revenue_streams[0].units_per_month_initial": "units_per_month_initial",
    "revenue_streams[0].variable_cost_per_unit": "variable_cost_per_unit",
    "revenue_streams[0].gross_margin_target": "gross_margin_target",
    "core.founding_capital": "founding_capital",
    "core.team_size": "team_size",
    "core.opex_salaries_monthly": "opex_salaries_monthly",
    "core.opex_rent_utilities_monthly": "opex_rent_utilities_monthly",
    "core.capex_initial": "capex_initial",
    "core.cash_gap_days": "cash_gap_days",
    "core.inventory_turnover_ratio": "inventory_turnover_ratio",
    "customer_dynamics.monthly_churn_rate": "monthly_churn_rate",
    "customer_dynamics.acquisition_cost_per_customer": "acquisition_cost_per_customer",
}


PROFILE_FIELD_DOCS: dict[str, str] = {
    "core.founding_capital": "Total initial capital (cash) available to fund the venture.",
    "core.team_size": "Headcount of paid team members at launch.",
    "core.capex_initial": "One-time setup investment (equipment, fit-out, deposits, inventory).",
    "core.opex_salaries_monthly": "Monthly salaries and labor cost total.",
    "core.opex_rent_utilities_monthly": "Monthly rent and utilities total.",
    "revenue_streams[0].price_per_unit": (
        "Price the customer pays per unit/transaction (per cup, per subscription, per order)."
    ),
    "revenue_streams[0].units_per_month_initial": (
        "Realistic monthly sales volume in units at launch."
    ),
    "revenue_streams[0].variable_cost_per_unit": (
        "Variable cost of goods sold per unit (ingredients, packaging, payment fees)."
    ),
    "customer_dynamics.acquisition_cost_per_customer": (
        "Cost to acquire one paying customer (CAC)."
    ),
    "customer_dynamics.monthly_churn_rate": (
        "Fraction of customers lost per month (e.g. 0.05 = 5%)."
    ),
}


def field_doc_for(path: str, terminology: dict[str, str] | None = None) -> str:
    base_doc = PROFILE_FIELD_DOCS.get(path, path)
    if not terminology:
        return base_doc
    terminology_key = _PATH_TO_TERMINOLOGY_KEY.get(path)
    if terminology_key and terminology_key in terminology:
        return f"{base_doc} (profile term: {terminology[terminology_key]})"
    return base_doc


def _idea_block(idea: BusinessIdea) -> str:
    constraints = "; ".join(idea.constraints) if idea.constraints else "(none stated)"
    capex_cap = f"{idea.capex_budget_cap}" if idea.capex_budget_cap is not None else "(unspecified)"
    return (
        f"Today: {idea.today.isoformat()}\n"
        f"Idea: {idea.description}\n"
        f"Location: {idea.location}\n"
        f"Currency: {idea.currency} "
        f"(ISO 4217 — all monetary fields MUST be in this currency)\n"
        f"Target audience: {idea.target_audience or '(unspecified)'}\n"
        f"Capex budget cap: {capex_cap} {idea.currency}\n"
        f"Time horizon: {idea.time_horizon_months} months\n"
        f"Constraints: {constraints}\n"
        f"Output language: {idea.language}\n"
    )


def _schema_block(schema_dict: dict[str, Any]) -> str:
    return json.dumps(schema_dict, indent=2, default=str, ensure_ascii=False)


def _attempts_block(attempts: dict[str, list[Attempt]]) -> str:
    if not attempts:
        return "(no attempts yet)"
    lines = []
    for field, history in attempts.items():
        lines.append(f"- {field}:")
        for a in history:
            q = a.query_or_question or ""
            q = (q[:120] + "…") if len(q) > 120 else q
            lines.append(f"    [iter={a.iteration}] {a.action} → {a.outcome} | {q}")
    return "\n".join(lines)


def _profile_context_block(
    profile_name: str,
    terminology: dict[str, str],
    critical_parameters: list[str],
) -> str:
    if not profile_name and not terminology and not critical_parameters:
        return "(no profile detected yet)"
    terms = ", ".join(f"{k}={v}" for k, v in terminology.items()) if terminology else "(none)"
    crits = ", ".join(critical_parameters) if critical_parameters else "(none)"
    return (
        f"Detected profile: {profile_name or '(none)'}\n"
        f"Profile-critical parameters (prioritize these): {crits}\n"
        f"Terminology (use these labels in user_question): {terms}"
    )


def planner_prompt(
    idea: BusinessIdea,
    schema_dict: dict[str, Any],
    attempts: dict[str, list[Attempt]],
    notes: list[str],
    iterations: int,
    max_iters: int,
    field_sources: dict[str, str],
    missing: list[str],
    profile_name: str = "",
    terminology: dict[str, str] | None = None,
    critical_parameters: list[str] | None = None,
) -> tuple[str, str]:
    system = """You are a research planner for a business feasibility analysis. The ReAct loop \
collects RAW INPUTS only into a BusinessSchema (dotted/indexed paths like \
'revenue_streams[0].price_per_unit', 'core.opex_salaries_monthly'). Derived metrics \
(margin, breakeven, payback) are computed deterministically downstream — do NOT try to \
fill them.

=== Source-driven action selection ===
For every missing field, choose the action based on its source label:
- source="web"    → ALWAYS pick "search" first. Only fall back to "ask_user" after one \
search attempt has failed (low_confidence / no_data outcome on the same target_field).
- source="either" → Pick "search" first. Fall back to "ask_user" after one failed search.
- source="user"   → Pick "ask_user". Do not search.
Do NOT ask the user about a "web" or "either" field before attempting a search at least once.

=== Action descriptions ===
- "search": research a missing field on the web. Set target_field (dotted path) and \
search_query. The query MUST include the location and the currency code or local term \
(so results return prices in the right currency). Do NOT hardcode any year unless trend \
data is needed; freshness is handled by the search tool.
- "reflect": only choose this when you have new observations and want to summarize the \
state and update strategy before deciding the next field. Cheap. Don't reflect twice in a row.
- "ask_user": ask the user one clear, open-ended question that invites their own estimate, \
assumption, constraint, or context. Prefer open-ended wording over multiple-choice wording. \
Use the profile terminology (when provided) for natural-sounding labels, but target_field \
MUST always be the dotted path. Do not anchor the user with example numbers or canned \
options unless the field is genuinely categorical and there are only a few natural choices.
- "finish": all needed fields are filled OR remaining gaps are user-only and have been asked.

Most ask_user questions should be open-ended. suggested_answers should usually be an empty \
list. Only emit suggested_answers when a short fixed-choice list is genuinely helpful, such as \
for clearly categorical questions with a small natural choice set. For numeric fields, prefer \
no suggested_answers.

Return only the structured decision."""

    notes_block = "\n".join(f"- {n}" for n in notes[-5:]) if notes else "(no notes yet)"
    sources_block = "\n".join(f"- {f}: source={s}" for f, s in field_sources.items())
    profile_block = _profile_context_block(
        profile_name, terminology or {}, critical_parameters or []
    )

    user = f"""=== Business idea ===
{_idea_block(idea)}

=== Profile context ===
{profile_block}

=== Field source hints (decide ask_user vs search) ===
{sources_block}

=== Current schema (raw inputs collected so far) ===
{_schema_block(schema_dict)}

Missing fields: {missing}

=== Attempt history ===
{_attempts_block(attempts)}

=== Recent notes from reflection ===
{notes_block}

=== Iteration budget ===
{iterations}/{max_iters}

Return only the structured decision."""

    return system, user


def observer_prompt(
    idea: BusinessIdea,
    target_field: str,
    field_doc: str,
    search_result: SearchResult,
) -> tuple[str, str]:
    system = f"""Extract a single FieldEvidence value for the target field from the search results.

=== Rules ===
- Currency: the value must be expressed in {idea.currency}. If the source uses a different \
currency (e.g. "$", "€", or anything other than {idea.currency}), DO NOT extract — return a \
value of 0 with confidence="low" and a note explaining the currency mismatch (the validator \
will reject it).
- Freshness: prefer the result with the most recent published_date. If multiple results give \
different values, prefer the most recent and most authoritative source.
- Range: if a range is given, use the midpoint.
- Unit: include a unit string like "{idea.currency}/month", "{idea.currency}", "units/month", \
or whatever fits the field.
- Source: copy the source URL and published_date verbatim if present.
- If nothing usable is found, set value=0, confidence="low", and explain in note (e.g. \
"no data found"). The orchestrator will treat low confidence as no_data.

Return only a single FieldEvidence object."""

    user = f"""=== Context ===
{_idea_block(idea)}

Target field (dotted path): {target_field}
Field meaning: {field_doc}

=== Search results ===
{search_result.render()}"""

    return system, user


def observer_user_answer_prompt(
    idea: BusinessIdea,
    target_field: str,
    field_doc: str,
    user_answer: str,
) -> tuple[str, str]:
    system = f"""Parse the user's free-text answer into a FieldEvidence for the target field.

=== Rules ===
- If the target field is numeric, return a numeric value (int or float). Currency-sensitive \
numeric fields must be in {idea.currency}. If the user wrote a different currency, convert if \
obvious; otherwise return value=0 with confidence="low" and a note.
- If the target field is textual or categorical, return a short normalized string value copied \
from the user's answer. For such fields, leave unit=None.
- Set source_url=None, source_date=today ({idea.today.isoformat()}), confidence="high" \
unless the user expressed uncertainty.
- If the user declined to answer or the answer is unparseable, return value=0, \
confidence="low", note explaining.

Return only a single FieldEvidence object."""

    user = (
        "=== Context ===\n"
        f"{_idea_block(idea)}\n"
        f"Target field (dotted path): {target_field}\n"
        f"Field meaning: {field_doc}\n\n"
        f'User answer: "{user_answer}"'
    )

    return system, user


def reflector_prompt(
    idea: BusinessIdea,
    schema_dict: dict[str, Any],
    attempts: dict[str, list[Attempt]],
    iterations: int,
    max_iters: int,
    missing: list[str],
) -> tuple[str, str]:
    system = """Summarize what is known and what is missing in ≤80 words. End with a one-line \
hint for the next planner step (which dotted-path field to chase next, and via which action). \
Return plain text, no JSON."""

    user = f"""=== Idea ===
{_idea_block(idea)}

=== Schema ===
{_schema_block(schema_dict)}

Missing: {missing}

=== Attempts ===
{_attempts_block(attempts)}

Iteration: {iterations}/{max_iters}"""

    return system, user


__all__ = [
    "PROFILE_FIELD_DOCS",
    "field_doc_for",
    "observer_prompt",
    "observer_user_answer_prompt",
    "planner_prompt",
    "reflector_prompt",
]
