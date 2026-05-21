from __future__ import annotations

import json
from typing import Any

from venturescope.contracts.field_docs import PROFILE_FIELD_DOCS, field_doc_for

from .schema import Attempt, BusinessIdea, SearchResult

_TIER_DESCRIPTIONS: dict[str, str] = {
    "indie": (
        "indie (solo founder / MVP / bootstrapped — freelance providers, small per-unit costs)"
    ),
    "smb": "smb (small team / funded startup — mixed freelance and agency providers)",
    "enterprise": ("enterprise (mature company / large team — agency and enterprise providers)"),
}


def _idea_block(idea: BusinessIdea) -> str:
    constraints = "; ".join(idea.constraints) if idea.constraints else "(none stated)"
    capex_cap = f"{idea.capex_budget_cap}" if idea.capex_budget_cap is not None else "(unspecified)"
    tier_raw = getattr(idea, "business_tier", None)
    tier_line = (
        _TIER_DESCRIPTIONS.get(tier_raw, "(unknown — pick conservative per-company sources)")
        if isinstance(tier_raw, str)
        else "(unknown — pick conservative per-company sources)"
    )
    return (
        f"Today: {idea.today.isoformat()}\n"
        f"Idea: {idea.description}\n"
        f"Location: {idea.location}\n"
        f"Currency: {idea.currency} "
        f"(ISO 4217 — all monetary fields MUST be in this currency)\n"
        f"Target audience: {idea.target_audience or '(unspecified)'}\n"
        f"Business tier: {tier_line}\n"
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
            component = f"#{a.target_component}" if a.target_component else ""
            lines.append(f"    [iter={a.iteration}] {a.action}{component} → {a.outcome} | {q}")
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
    acquisition_tasks: list[str] | None = None,
    profile_name: str = "",
    terminology: dict[str, str] | None = None,
    critical_parameters: list[str] | None = None,
    last_calculation_status: str | None = None,
    last_calculation_errors: list[str] | None = None,
    composite_fields: list[str] | None = None,
) -> tuple[str, str]:
    system = """You are a research planner for a business feasibility analysis. The ReAct loop \
collects RAW INPUTS only into a BusinessSchema (dotted/indexed paths like \
'revenue_streams[0].price_per_unit', 'core.opex_salaries_monthly'). Derived metrics \
(margin, breakeven, payback) are computed deterministically downstream — do NOT try to \
fill them.

Canonical schema fields are calculator-facing model inputs, not necessarily user-facing \
questions. When an open acquisition task names a component for a derived field, ask/search \
for that component in business language and do not ask the user for the aggregate field.

=== Source-driven action selection ===
For every missing field, choose the action based on its source label:
- source="web"      → ALWAYS pick "search" first. Only fall back to "ask_user" after one \
search attempt has failed (low_confidence / no_data outcome on the same target_field).
- source="web→user" → Pick "search" first. Fall back to "ask_user" after one failed search.
- source="user→web" → Pick "ask_user" first. Only "search" after the user signals uncertainty.
- source="user"     → Pick "ask_user". Do not search.
Do NOT ask the user about a "web" or "web→user" field before attempting a search at least \
once. Treat "web→user" the same as "web" for the first attempt — the arrow is a fallback \
order, not permission to skip the search.

=== Composite fields require target_component ===
A subset of fields (listed in the user message under "Composite fields") are aggregates \
of named sub-components. For those fields, a "search" decision MUST set target_component \
to one specific component key from the open acquisition tasks, and the search_query MUST \
be about THAT component, not the aggregate total. Writing a single web result to the \
aggregate is rejected by the calculator. Even ONE real, itemized component is enough — \
e.g. ``target_field=core.capex_initial`` with ``target_component="coffee_machine"`` and \
``search_query="commercial coffee machine price"`` is valid (FX layer converts; region is \
optional and only useful if local market truly differs from global); \
``target_field=core.capex_initial`` with no target_component and a query like \
"total startup capex for X business" is FORBIDDEN.

=== Canonical financial glossary (use these exact terms in queries) ===
- ``customer_dynamics.acquisition_cost_per_customer`` → "customer acquisition cost" / \
"CAC" / "marketing cost per customer". Never "cost per acquisition", "inside sales cost", \
"lead cost".
- ``variable_cost_per_unit`` components → "cost of goods sold per unit (COGS)" / "marginal \
cost per unit" / "per-delivery fulfilment cost". For B2B businesses, avoid retail \
postal/courier rates aimed at individual consumers.
- ``capex_initial`` components → name the specific asset ("commercial coffee machine", \
"delivery van", "office buildout"). Region is optional; do NOT include currency code in \
the query (FX layer handles conversion). Avoid generic phrases like "packaging bins" \
that describe one minor piece of a larger aggregate.
- ``opex_other_monthly`` components → name the specific recurring service ("accounting \
software monthly", "business bank account fees", "small office insurance").
- ``opex_marketing_monthly`` components → per-channel spend ("Google Ads monthly budget \
small B2B", "LinkedIn Ads monthly spend").

=== Action descriptions ===
- "search": research a missing field on the web. Set target_field (dotted path) and \
search_query. For composite fields (see above) set target_component as well. \
\
Geo/currency anchoring depends on the field's nature: \
\
  (a) MONETARY or LOCATION-DEPENDENT fields — salaries, rent, prices (price_per_unit), \
CAC, capex items, marketing/opex components, tax rates, anything denominated in money or \
that genuinely varies by jurisdiction. NEVER include the target currency code \
({idea.currency}) in the query — the downstream FX layer converts any source currency to \
{idea.currency} automatically, so demanding "EUR"/"USD"/etc. in the query needlessly \
filters out the bulk of relevant pages (most global SaaS / labour data is priced in USD). \
Country/region ({idea.location}) is OPTIONAL: include it ONLY for fields that genuinely \
vary by jurisdiction in a way that source filtering can capture — local rent, local \
salaries, region-specific taxes. For globally-priced things (SaaS subscription \
price_per_unit, generic capex like a "commercial coffee machine", marketing CPMs on \
global platforms) OMIT location too — regional applicability is handled in the reduce \
step via business context, not by query narrowing. Templates: \
"<topic>" (global), or "<topic> in {idea.location}" (when local market truly differs). \
The matching ``measurement_spec`` MUST state: "accept sources in any currency — FX \
conversion to {idea.currency} happens downstream". \
\
  (b) RATE / RATIO / PERCENTAGE fields that describe consumer behaviour or business \
dynamics and are NOT country-specific — monthly_churn_rate, conversion_rate, retention, \
organic growth rates, etc. — OMIT both location and currency. These depend on \
industry/segment, not jurisdiction; pinning them to a country narrows the web outlook \
to weaker localized pages. Template: "<topic> for <industry/segment>". \
\
Do NOT hardcode any year unless trend data is needed; freshness is handled by the search \
tool.
- "reflect": only choose this when you have new observations and want to summarize the \
state and update strategy before deciding the next field. Cheap. Don't reflect twice in a row.
- "ask_user": ask the user one clear, open-ended question that invites their own estimate, \
assumption, constraint, or context. Prefer open-ended wording over multiple-choice wording. \
Prefer this for fields with source="user" or source="user→web", or for fields with \
source="web→user" after at most one failed web search. Use the profile terminology (when \
provided) for natural-sounding labels, but target_field MUST always be the dotted path. \
Do not anchor the user with example numbers or canned options unless the field is genuinely \
categorical and there are only a few natural choices.
- "calculate": run the deterministic calculator when the profile has one and inputs look \
sufficient. Do not emit this for unsupported profiles.
- "finish": all needed fields are filled OR remaining gaps are user-only and have been asked.

If the last calculator status is BLOCKED, use its errors to decide the next missing input. \
When asking the user after BLOCKED, explicitly say that the financial model was already \
attempted and still needs the requested input.

Most ask_user questions should be open-ended. suggested_answers should usually be an empty \
list. Only emit suggested_answers when a short fixed-choice list is genuinely helpful, such as \
for clearly categorical questions with a small natural choice set. For numeric fields, prefer \
no suggested_answers.

Return only the structured decision."""

    notes_block = "\n".join(f"- {n}" for n in notes[-5:]) if notes else "(no notes yet)"
    sources_block = "\n".join(f"- {f}: source={s}" for f, s in field_sources.items())
    composite_block = (
        "\n".join(f"- {p}" for p in composite_fields)
        if composite_fields
        else "(none — every field accepts a direct aggregate value)"
    )
    acquisition_block = (
        "\n".join(f"- {task}" for task in acquisition_tasks)
        if acquisition_tasks
        else "(no open component tasks)"
    )
    profile_block = _profile_context_block(
        profile_name, terminology or {}, critical_parameters or []
    )
    calculation_errors = last_calculation_errors or []
    calculation_block = (
        f"last_calculation_status: {last_calculation_status or '(not attempted)'}\n"
        f"last_calculation_errors: {calculation_errors or '(none)'}"
    )

    user = f"""=== Business idea ===
{_idea_block(idea)}

=== Profile context ===
{profile_block}

=== Field source hints (decide ask_user vs search) ===
{sources_block}

=== Composite fields (search MUST set target_component for these paths) ===
{composite_block}

=== Current schema (raw inputs collected so far) ===
{_schema_block(schema_dict)}

Missing fields: {missing}

Open acquisition component tasks:
{acquisition_block}

=== Calculator feedback ===
{calculation_block}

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

=== DEFINITION MATCH (critical) ===
BEFORE picking a value, verify the source uses the SAME definition as the target field meaning. \
Sources often report similar-sounding but different metrics:

- SCOPE MISMATCH (most damaging, check first): industry / market / country totals are NOT \
per-company budgets. If the source describes "total digital advertising market in <country>", \
"sector revenue", "industry spend", "all companies combined", "country-wide", or any aggregate \
across multiple businesses — it is NOT a value for ONE company. REJECT such sources for \
per-company target fields (any OPEX, CAPEX, CAC, price). Search again with a narrower query \
("average per-company", "small business", "single-company benchmark") or return value=0 with \
confidence="low".
- TIER MISMATCH: per-company budgets vary 10-100× across provider tiers. The business's \
declared tier is shown in the "Business tier" line of the context block. An "agency quote", \
"enterprise pricing", or "managed service" tier is NOT comparable to "freelance", "indie", \
or "MVP" tier. If the source describes a provider tier different from the business tier, \
flag the mismatch in the note and prefer same-tier sources (freelance marketplaces for indie, \
agency proposals for enterprise). When the business tier is unknown, prefer the conservative \
end (lower-tier / freelance / per-unit pricing) and note the assumption.
- "per customer/user": signup/registration ≠ trial user ≠ paying customer. \
These differ by 3–30× (typical signup→paid conversion rate).
- "salary": net take-home ≠ gross-before-tax ≠ fully-loaded employer cost \
(gross + ~30–50% payroll taxes/benefits).
- "rent": base rent ≠ rent + utilities ≠ rent + utilities + common area maintenance.
- "marketing": paid ad spend ≠ total marketing OPEX (paid + agency + tools + team).
- "variable cost per unit": BOM only ≠ BOM + assembly ≠ fully-loaded incl. freight/duties.
- "churn": revenue churn ≠ customer churn; monthly rate ≠ annual rate.

If the source uses a DIFFERENT definition than the target field meaning:
  (a) Convert with an EXPLICIT stated assumption — e.g. \
"source = $45 paid-customer CAC; target = signup CPA; assumed 20% signup→paid conversion → ≈$9". \
Record the assumption in the note.
  (b) OR set confidence="low" and explain the mismatch in note \
(e.g. "source reports gross salary, target needs fully-loaded employer cost; no payroll-cost \
multiplier found for this country").

NEVER silently pick a number that matches the target field's surface name but uses a different \
definition. Definition match is more important than freshness or source authority.

=== Rules ===
- Currency: the value MUST be expressed in {idea.currency}. If the source uses a different \
currency (e.g. "$", "€", or anything other than {idea.currency}), CONVERT the number to \
{idea.currency} using a reasonable approximate exchange rate (use widely-known recent rates; \
no fancy precision needed). Set unit to "{idea.currency}" or "{idea.currency}/month" — never \
the foreign code. In the note, record the original number, the source currency, and the \
approximate rate you used, e.g. "converted from 100 USD at ≈1 USD ≈ 90 RUB". Only fall back \
to value=0 / confidence="low" if NO source-currency value can be parsed or no plausible rate \
can be estimated.
- Freshness: prefer the result with the most recent published_date. If multiple results give \
different values, prefer the most recent and most authoritative source.
- Range: if a range is given, use the midpoint.
- RATE / TAX FIELDS: any field whose path contains "_rate", "_fraction", or "_tax_rate" is \
stored as a percentage 0-100. Source "5%" → store 5, NOT 0.05. Source already in fraction form \
("0.05" with no % sign) must be multiplied by 100 before storing: 0.05 → 5. The calculator \
divides by 100 internally.
- PERCENT COMPONENTS: same percent convention applies to component-level percent values: \
"1%" becomes 1.0 and "30%" becomes 30.0.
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


def observer_multi_component_prompt(
    idea: BusinessIdea,
    target_field: str,
    field_doc: str,
    user_answer: str,
    components: list[tuple[str, str]],
) -> tuple[str, str]:
    """Prompt for extracting values for several components from a single user message.

    ``components`` is a list of ``(key, label)`` pairs. The model should return one
    entry per key it can find a numeric value for; absent components must be
    omitted (not zero-filled).
    """
    component_lines = "\n".join(f"- key={key}: {label}" for key, label in components)
    system = f"""Parse the user's free-text answer into per-component numeric values.

The user was asked about a composite parameter that has been broken into several \
sub-components. The user may answer for one component, several, or all of them in a \
single message — extract every numeric value that maps to one of the provided keys.

=== Rules ===
- For each component the user provided a value for, return one entry with:
  * key — exactly one of the provided keys, copied verbatim
  * value — numeric (int or float) in {idea.currency}
  * confidence — "high" if the user named the component clearly, "medium" if you had \
to infer the mapping, "low" if uncertain
- DO NOT invent components that aren't in the provided list.
- DO NOT include components the user didn't mention — leave them out entirely.
- ZERO IS A VALID ANSWER — "0", "$0", "zero", "none", "n/a" → value=0, confidence="high".
- If the user wrote a different currency, CONVERT each value to {idea.currency} using a \
recent widely-known approximate exchange rate. Store the converted number; never store the \
foreign value.
- If the answer is unparseable or refuses to answer ("don't know", "skip"), return an \
empty list.

Return only the structured object."""
    user = (
        "=== Context ===\n"
        f"{_idea_block(idea)}\n"
        f"Target field (dotted path): {target_field}\n"
        f"Field meaning: {field_doc}\n\n"
        f"Components to extract (key — label):\n{component_lines}\n\n"
        f'User answer: "{user_answer}"'
    )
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
numeric fields MUST be in {idea.currency}. If the user wrote a different currency, CONVERT to \
{idea.currency} using a reasonable approximate exchange rate (recent widely-known rate). Set \
unit to "{idea.currency}" or "{idea.currency}/month" — never the foreign code. In the note, \
record the original number, the source currency, and the rate used \
(e.g. "converted from 100 USD at ≈1 USD ≈ 90 RUB"). Only return value=0 / confidence="low" \
when the user gave no number you can parse at all.
- RATE / TAX FIELDS — any field whose path contains "_rate", "_fraction", or "_tax_rate" \
(e.g. churn_rate, effective_tax_rate) is stored as a percentage 0-100. If the user gives "3" \
meaning 3%, store 3. If the user gives "0.04" they meant 4% — store 4. If the user gives "97" \
or "97%", store 97. The calculator divides by 100 internally; do NOT pre-convert to a fraction.
- PERCENT COMPONENTS — same percent convention applies to component-level percent values: \
"1%" becomes 1.0 and "30%" becomes 30.0.
- If the target field is textual or categorical, return a short normalized string value copied \
from the user's answer. For such fields, leave unit=None.
- ZERO IS A VALID ANSWER — if the user writes "0", "$0", "zero", "none", "N/A", \
"not applicable", or any equivalent, return value=0, confidence="high". \
Do NOT mark this as low confidence.
- Set source_url=None, source_date=today ({idea.today.isoformat()}), confidence="high" \
unless the user expressed uncertainty.
- If the user explicitly refuses to answer (e.g. "I don't know", "skip", "no idea") \
or the answer is completely unparseable gibberish, return value=0, confidence="low", \
note explaining.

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
    "observer_multi_component_prompt",
    "observer_prompt",
    "observer_user_answer_prompt",
    "planner_prompt",
    "reflector_prompt",
]
