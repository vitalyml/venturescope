from __future__ import annotations

from .schema import Attempt, BusinessIdea, BusinessPlan, SearchResult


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


def _plan_block(plan: BusinessPlan) -> str:
    return plan.model_dump_json(indent=2)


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


def planner_prompt(
    idea: BusinessIdea,
    plan: BusinessPlan,
    attempts: dict[str, list[Attempt]],
    notes: list[str],
    iterations: int,
    max_iters: int,
    field_sources: dict[str, str],
) -> str:
    missing = plan.missing()
    notes_block = "\n".join(f"- {n}" for n in notes[-5:]) if notes else "(no notes yet)"
    sources_block = "\n".join(f"- {f}: source={s}" for f, s in field_sources.items())
    return f"""You are a research planner for a business feasibility analysis. The ReAct loop \
collects RAW INPUTS only (unit price, COGS, fixed costs, capex, expected volume). Derived \
metrics (margin, breakeven, payback) are computed deterministically downstream — do NOT try \
to fill them.

=== Business idea ===
{_idea_block(idea)}

=== Field source hints (decide ask_user vs search) ===
{sources_block}

=== Current plan (raw inputs collected so far) ===
{_plan_block(plan)}

Missing fields: {missing}

=== Attempt history ===
{_attempts_block(attempts)}

=== Recent notes from reflection ===
{notes_block}

=== Iteration budget ===
{iterations}/{max_iters}

=== Decide ONE action ===
- "search": research a missing field on the web. Set target_field and search_query. \
The query MUST include the location (e.g. "{idea.location}") and the currency code \
"{idea.currency}" or local term (so results return prices in the right currency). \
Do NOT hardcode any year unless trend data is needed; freshness is handled by the search tool.
- "reflect": only choose this when you have new observations and want to summarize the \
state and update strategy before deciding the next field. Cheap. Don't reflect twice in a row.
- "ask_user": ask the user a direct question. Prefer this for fields with source="user", \
or for fields with source="either" after at most one failed web search.
- "finish": all needed fields are filled OR remaining gaps are user-only and have been asked.

Return only the structured decision."""


def observer_prompt(
    idea: BusinessIdea,
    target_field: str,
    field_doc: str,
    search_result: SearchResult,
) -> str:
    return f"""Extract a single FieldEvidence value for the target field from the search results.

=== Context ===
{_idea_block(idea)}

Target field: {target_field}
Field meaning: {field_doc}

=== Search results ===
{search_result.render()}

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


def observer_user_answer_prompt(
    idea: BusinessIdea,
    target_field: str,
    field_doc: str,
    user_answer: str,
) -> str:
    return f"""Parse the user's free-text answer into a FieldEvidence for the target field.

=== Context ===
{_idea_block(idea)}

Target field: {target_field}
Field meaning: {field_doc}

User answer: "{user_answer}"

=== Rules ===
- Currency: the value must be in {idea.currency}. If the user wrote a different currency, \
convert if obvious; otherwise return value=0 with confidence="low" and a note.
- Set source_url=None, source_date=today ({idea.today.isoformat()}), confidence="high" \
unless the user expressed uncertainty.
- If the user declined to answer or the answer is unparseable, return value=0, \
confidence="low", note explaining.

Return only a single FieldEvidence object."""


def reflector_prompt(
    idea: BusinessIdea,
    plan: BusinessPlan,
    attempts: dict[str, list[Attempt]],
    iterations: int,
    max_iters: int,
) -> str:
    return f"""Summarize what is known and what is missing in ≤80 words. End with a one-line \
hint for the next planner step (which field to chase next, and via which action).

=== Idea ===
{_idea_block(idea)}

=== Plan ===
{_plan_block(plan)}

Missing: {plan.missing()}

=== Attempts ===
{_attempts_block(attempts)}

Iteration: {iterations}/{max_iters}

Return plain text, no JSON."""


FIELD_DOCS: dict[str, str] = {
    "unit_price": (
        "Average price the customer pays per unit/transaction (e.g., per cup of coffee)."
    ),
    "cogs_per_unit": (
        "Variable cost of goods sold per unit (ingredients, packaging, payment fees)."
    ),
    "expected_monthly_volume": (
        "Realistic monthly sales volume in units for this format and location."
    ),
    "monthly_fixed_costs": (
        "Monthly recurring fixed costs total (rent + utilities + labor + licenses)."
    ),
    "initial_capex": (
        "One-time setup investment (equipment, fit-out, deposits, opening inventory)."
    ),
}
