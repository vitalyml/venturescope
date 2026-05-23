"""Shared semantic descriptions of business fields.

Used by both the planner (for prompt building) and the search subagent
(for the metric_definition the agent is asked to find). Lives in
``contracts/`` rather than ``planner/`` so the search module can import
it without creating a planner → search cycle.

Must not import from ``venturescope.planner.*`` — keep this module
dependency-light: standard library + Pydantic only.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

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
    "core.capex_initial": (
        "One-time setup investment to launch (equipment, fit-out, deposits, initial "
        "inventory; for digital products: MVP development). Full launch cost, "
        "not just equipment subset."
    ),
    "core.opex_salaries_monthly": (
        "Monthly fully-loaded employer cost of salaries: gross pay PLUS payroll taxes "
        "and benefits (typically +30–50% over net take-home). NOT net pay alone, "
        "NOT gross-before-tax alone."
    ),
    "core.opex_rent_utilities_monthly": (
        "Monthly base rent PLUS utilities (electricity, water, internet, heating); "
        "include common area maintenance if standard for the locale. NOT base rent alone."
    ),
    "core.opex_marketing_monthly": (
        "Total monthly marketing OPEX: paid ads + agency fees + tools + content/team "
        "costs. NOT paid ad spend alone, NOT a single channel."
    ),
    "core.opex_other_monthly": (
        "All other monthly operating expenses not captured by salaries/rent/marketing: "
        "software subscriptions, insurance, accounting, admin, misc. Plug for residual OPEX."
    ),
    "core.fixed_serving_cost_monthly": (
        "Monthly fixed cost of running the product/service infrastructure that does NOT "
        "scale with the number of customers or units sold. "
        "NOT per-unit costs (those go to revenue_streams[0].variable_cost_per_unit), "
        "NOT office rent (opex_rent_utilities), NOT general admin tooling (opex_other)."
    ),
    "revenue_streams[0].price_per_unit": (
        "Price the customer pays per unit/transaction (per cup, per subscription, per order)."
    ),
    "revenue_streams[0].units_per_month_initial": (
        "Realistic monthly sales volume in units at launch."
    ),
    "revenue_streams[0].variable_cost_per_unit": (
        "Fully-loaded variable cost incurred per unit sold — the cost that grows with "
        "each additional unit and is subtracted from price to yield gross margin per "
        "unit. The breakdown depends entirely on the business described in the context; "
        "do NOT use a generic component list — derive applicable cost categories from "
        "the actual product type. ONLY include costs that scale per-unit; costs that "
        "do not scale with N belong to core.fixed_serving_cost_monthly, NOT here."
    ),
    "customer_dynamics.acquisition_cost_per_customer": (
        "Cost to acquire one PAYING customer (full CAC across paid + organic channels, "
        "including conversion losses from signup to paying). "
        "NOT registration CPA, NOT signup CPA, NOT lead cost."
    ),
    "customer_dynamics.monthly_churn_rate": (
        "Monthly share of PAYING customers lost (customer churn, not revenue churn). "
        'Monthly rate, not annual. Store as a percentage 0-100: "5%" means 5, NOT 0.05. '
        "The calculator divides by 100 internally; do NOT pre-convert."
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


class ContributingSource(BaseModel):
    """One source that contributed to a FieldEvidence value.

    Search produces a list of these alongside the chosen value so the UI
    can show per-source attribution and the planner can record an audit
    trail. Frozen because evidence is an immutable observation snapshot.
    """

    model_config = ConfigDict(frozen=True)

    url: str = Field(..., description="Canonical source URL (post HEAD-resolve)")
    domain: str = Field(..., description="Hostname for display, e.g. 'rics.org'")
    value: float | None = Field(
        None,
        description=(
            "Value extracted from this source, already converted to the "
            "evidence's target currency. Null if the source was kept as "
            "supporting context without a number."
        ),
    )
    unit: str | None = Field(None, description="Unit as extracted from the source")
    excerpt: str | None = Field(
        None, description="Verbatim quote from the source containing the value"
    )
    weight: float = Field(
        1.0,
        description=(
            "Relative weight in averaging (1.0 = equal). Reserved for future "
            "use; current map-reduce treats kept primary sources equally."
        ),
    )


__all__ = [
    "PROFILE_FIELD_DOCS",
    "ContributingSource",
    "field_doc_for",
]
