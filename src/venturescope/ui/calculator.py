"""Build a BusinessDocument from edited scalar inputs and run the calculator.

Defaults reproduce the FitTrack example from
``notebooks/calculator/fittrack_calculation.py``: a single $9.99/mo subscription
in the US with a 4-month pre-launch horizon.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st

from venturescope.calculators.subscription_recurring import calculate_subscription_recurring
from venturescope.contracts import (
    AtomicParameter,
    BusinessDocument,
    CoreSchema,
    CustomerDynamics,
    Parameter,
    ParameterAggregation,
    ParameterComponent,
    ParameterStatus,
    RevenueStream,
    SourceType,
    SubscriptionRecurringSummary,
)

# Calculator requires components on these aggregate paths.
_REQUIRES_COMPONENTS: frozenset[str] = frozenset(
    {
        "variable_cost_per_unit",
        "opex_salaries_monthly",
        "opex_marketing_monthly",
        "opex_other_monthly",
        "capex_initial",
    }
)


@dataclass(frozen=True)
class InputSpec:
    key: str
    group: str
    label: str
    unit: str
    default: float
    confidence: float
    valid_range: tuple[float, float] | None = None
    scale: float = 1.0
    min_value: float = 0.0
    description: str = ""
    is_int: bool = False
    currency: str | None = None


CURRENCY_DEFAULT = "USD"
REGION_DEFAULT = "US"


# Defaults mirror notebooks/calculator/fittrack_calculation.py.
INPUT_SPECS: list[InputSpec] = [
    # ── Revenue stream ──────────────────────────────────────────────
    InputSpec(
        key="price_per_unit",
        group="Revenue",
        label="Price per subscriber",
        unit="USD / subscriber / month",
        default=9.99,
        confidence=0.92,
        valid_range=(7.99, 12.99),
        currency=CURRENCY_DEFAULT,
        description="Monthly subscription price.",
    ),
    InputSpec(
        key="units_per_month_initial",
        group="Revenue",
        label="Starting subscribers",
        unit="subscribers",
        default=0.0,
        confidence=1.0,
        description=(
            "Active subscribers before month 1. Must be 0 when "
            "launch_horizon_months > 0 (V1 constraint)."
        ),
    ),
    InputSpec(
        key="organic_new_subscribers_per_month",
        group="Revenue",
        label="Organic new subs / month",
        unit="subscribers / month",
        default=0.0,
        confidence=0.90,
        description="Flat monthly organic adds. 0 means pure paid acquisition.",
    ),
    InputSpec(
        key="variable_cost_per_unit",
        group="Revenue",
        label="Variable cost / subscriber",
        unit="USD / subscriber / month",
        default=3.30,
        confidence=0.85,
        valid_range=(2.80, 4.20),
        currency=CURRENCY_DEFAULT,
        description="Payment fees, infra, content licensing per active subscriber.",
    ),
    # ── Customer dynamics ───────────────────────────────────────────
    InputSpec(
        key="acquisition_cost_per_customer",
        group="Customer dynamics",
        label="CAC",
        unit="USD / new subscriber",
        default=28.0,
        confidence=0.65,
        valid_range=(18.0, 45.0),
        currency=CURRENCY_DEFAULT,
        description="Blended paid CAC across channels.",
    ),
    InputSpec(
        key="monthly_churn_rate",
        group="Customer dynamics",
        label="Monthly churn",
        unit="% / month",
        default=0.08,
        confidence=0.70,
        valid_range=(0.05, 0.15),
        scale=100.0,
        description="Share of subscribers cancelling per month.",
    ),
    # ── Monthly OPEX (single scalar per group) ──────────────────────
    InputSpec(
        key="opex_salaries_monthly",
        group="Monthly OPEX",
        label="Salaries",
        unit="USD / month",
        default=1_000.0,
        confidence=0.78,
        valid_range=(800.0, 4_000.0),
        currency=CURRENCY_DEFAULT,
        description="Founder draw and any payroll.",
    ),
    InputSpec(
        key="opex_rent_utilities_monthly",
        group="Monthly OPEX",
        label="Rent and utilities",
        unit="USD / month",
        default=280.0,
        confidence=0.90,
        currency=CURRENCY_DEFAULT,
        description="Workspace, internet, mobile.",
    ),
    InputSpec(
        key="opex_software_tools_monthly",
        group="Monthly OPEX",
        label="Software and tools",
        unit="USD / month",
        default=940.0,
        confidence=0.82,
        valid_range=(700.0, 1_400.0),
        currency=CURRENCY_DEFAULT,
        description="Cloud, video CDN, analytics, dev tools.",
    ),
    InputSpec(
        key="opex_marketing_monthly",
        group="Monthly OPEX",
        label="Marketing",
        unit="USD / month",
        default=5_000.0,
        confidence=0.70,
        valid_range=(3_000.0, 7_000.0),
        currency=CURRENCY_DEFAULT,
        description="Paid acquisition budget. Drives new_paid = marketing / CAC.",
    ),
    InputSpec(
        key="opex_other_monthly",
        group="Monthly OPEX",
        label="Other OPEX",
        unit="USD / month",
        default=430.0,
        confidence=0.85,
        currency=CURRENCY_DEFAULT,
        description="Accounting, payment admin, insurance.",
    ),
    # ── Capital and timing ─────────────────────────────────────────
    InputSpec(
        key="capex_initial",
        group="Capital and timing",
        label="Initial CAPEX",
        unit="USD",
        default=11_200.0,
        confidence=0.85,
        valid_range=(8_000.0, 15_000.0),
        currency=CURRENCY_DEFAULT,
        description="One-off pre-launch spend (content, brand, legal, devices).",
    ),
    InputSpec(
        key="founding_capital",
        group="Capital and timing",
        label="Starting capital",
        unit="USD",
        default=50_000.0,
        confidence=0.90,
        valid_range=(40_000.0, 70_000.0),
        currency=CURRENCY_DEFAULT,
        description="Cash on hand before month 1.",
    ),
    InputSpec(
        key="launch_horizon_months",
        group="Capital and timing",
        label="Launch horizon",
        unit="months",
        default=4.0,
        confidence=0.85,
        is_int=True,
        description="Pre-revenue months before first paying subscriber.",
    ),
    InputSpec(
        key="target_runway_months",
        group="Capital and timing",
        label="Target runway",
        unit="months",
        default=12.0,
        confidence=0.85,
        is_int=True,
        min_value=1.0,
        description="Survival target; used by Monte Carlo target-runway probabilities.",
    ),
    InputSpec(
        key="effective_tax_rate",
        group="Capital and timing",
        label="Effective tax rate",
        unit="%",
        default=0.21,
        confidence=0.80,
        valid_range=(0.15, 0.27),
        scale=100.0,
        description="Tax applied only on positive monthly gross profit.",
    ),
]


def default_params() -> dict[str, float]:
    return {spec.key: spec.default for spec in INPUT_SPECS}


def _spec_by_key(key: str) -> InputSpec:
    for spec in INPUT_SPECS:
        if spec.key == key:
            return spec
    raise KeyError(key)


def _scalar_param(
    value: Any,
    *,
    unit: str | None = None,
    currency: str | None = None,
    confidence: float = 0.85,
    valid_range: tuple[float, float] | None = None,
) -> Parameter:
    return Parameter(
        value=value,
        unit=unit,
        currency=currency,
        status=ParameterStatus.FOUND,
        source=SourceType.USER,
        source_ref="ui calculator input",
        confidence=confidence,
        valid_range=valid_range,
    )


_UNIT_BY_KEY: dict[str, str] = {
    "monthly_churn_rate": "fraction",
    "effective_tax_rate": "fraction",
    "launch_horizon_months": "month",
    "target_runway_months": "month",
    "units_per_month_initial": "active subscribers",
    "organic_new_subscribers_per_month": "subscribers/month",
    "capex_initial": "money",
    "founding_capital": "money",
    "opex_salaries_monthly": "money/month",
    "opex_rent_utilities_monthly": "money/month",
    "opex_software_tools_monthly": "money/month",
    "opex_marketing_monthly": "money/month",
    "opex_other_monthly": "money/month",
    "price_per_unit": "money/month",
    "variable_cost_per_unit": "money/subscriber/month",
    "acquisition_cost_per_customer": "money/subscriber",
}


def _param_from_spec(spec: InputSpec, raw_value: float) -> Parameter:
    value: Any = int(round(raw_value)) if spec.is_int else float(raw_value)
    unit = _UNIT_BY_KEY.get(spec.key)
    if spec.key in _REQUIRES_COMPONENTS:
        return _aggregate_param(
            float(raw_value),
            unit=unit,
            currency=spec.currency,
            confidence=spec.confidence,
            valid_range=spec.valid_range,
            label=spec.label,
        )
    return _scalar_param(
        value,
        unit=unit,
        currency=spec.currency,
        confidence=spec.confidence,
        valid_range=spec.valid_range,
    )


def _aggregate_param(
    value: float,
    *,
    unit: str | None,
    currency: str | None,
    confidence: float,
    valid_range: tuple[float, float] | None,
    label: str,
) -> Parameter:
    """Wrap a scalar value as a single-component SUM aggregate.

    The calculator rejects bare aggregates on certain paths (capex, several
    opex groups, variable_cost_per_unit). One explanatory component carries
    the same value so the aggregate validates.
    """
    component = ParameterComponent(
        key="ui_total",
        label=AtomicParameter[str](
            value=label,
            status=ParameterStatus.FOUND,
            source=SourceType.USER,
            confidence=confidence,
        ),
        category=AtomicParameter[str](
            value="ui_aggregate",
            status=ParameterStatus.FOUND,
            source=SourceType.USER,
            confidence=confidence,
        ),
        value=AtomicParameter[float](
            value=float(value),
            unit=unit,
            currency=currency,
            status=ParameterStatus.FOUND,
            source=SourceType.USER,
            source_ref="ui calculator input",
            confidence=confidence,
        ),
    )
    return Parameter[float](
        value=float(value),
        unit=unit,
        currency=currency,
        status=ParameterStatus.FOUND,
        source=SourceType.USER,
        source_ref="ui calculator aggregate",
        confidence=confidence,
        valid_range=valid_range,
        aggregation=ParameterAggregation.SUM,
        components_aggregation_valid=True,
        components=[component],
    )


def build_document(params: dict[str, float]) -> BusinessDocument:
    p = {key: float(params[key]) for key in (spec.key for spec in INPUT_SPECS)}

    return BusinessDocument(
        active_profile_name="subscription_recurring",
        domain_profile_name="subscription_recurring",
        core=CoreSchema(
            region=_scalar_param(REGION_DEFAULT, confidence=0.85),
            currency=_scalar_param(CURRENCY_DEFAULT, confidence=1.0),
            launch_horizon_months=_param_from_spec(
                _spec_by_key("launch_horizon_months"), p["launch_horizon_months"]
            ),
            founding_capital=_param_from_spec(
                _spec_by_key("founding_capital"), p["founding_capital"]
            ),
            target_runway_months=_param_from_spec(
                _spec_by_key("target_runway_months"), p["target_runway_months"]
            ),
            capex_initial=_param_from_spec(_spec_by_key("capex_initial"), p["capex_initial"]),
            opex_salaries_monthly=_param_from_spec(
                _spec_by_key("opex_salaries_monthly"), p["opex_salaries_monthly"]
            ),
            opex_rent_utilities_monthly=_param_from_spec(
                _spec_by_key("opex_rent_utilities_monthly"), p["opex_rent_utilities_monthly"]
            ),
            opex_software_tools_monthly=_param_from_spec(
                _spec_by_key("opex_software_tools_monthly"), p["opex_software_tools_monthly"]
            ),
            opex_marketing_monthly=_param_from_spec(
                _spec_by_key("opex_marketing_monthly"), p["opex_marketing_monthly"]
            ),
            opex_other_monthly=_param_from_spec(
                _spec_by_key("opex_other_monthly"), p["opex_other_monthly"]
            ),
            effective_tax_rate=_param_from_spec(
                _spec_by_key("effective_tax_rate"), p["effective_tax_rate"]
            ),
        ),
        revenue_streams=[
            RevenueStream(
                name=_scalar_param("Monthly subscription", confidence=0.95),
                price_per_unit=_param_from_spec(
                    _spec_by_key("price_per_unit"), p["price_per_unit"]
                ),
                units_per_month_initial=_param_from_spec(
                    _spec_by_key("units_per_month_initial"), p["units_per_month_initial"]
                ),
                organic_new_subscribers_per_month=_param_from_spec(
                    _spec_by_key("organic_new_subscribers_per_month"),
                    p["organic_new_subscribers_per_month"],
                ),
                variable_cost_per_unit=_param_from_spec(
                    _spec_by_key("variable_cost_per_unit"), p["variable_cost_per_unit"]
                ),
            )
        ],
        customer_dynamics=CustomerDynamics(
            acquisition_cost_per_customer=_param_from_spec(
                _spec_by_key("acquisition_cost_per_customer"),
                p["acquisition_cost_per_customer"],
            ),
            monthly_churn_rate=_param_from_spec(
                _spec_by_key("monthly_churn_rate"), p["monthly_churn_rate"]
            ),
        ),
    )


def run_calculation(
    params: dict[str, float],
    *,
    projection_months: int,
    monte_carlo_runs: int,
    random_seed: int,
) -> BusinessDocument:
    """Build the document and run the calculator.

    Not cached: ``@st.cache_data`` rejects ``BusinessDocument`` returns, and
    the calculator is fast enough (~1–3 s with default Monte Carlo runs).
    """
    document = build_document(params)
    return calculate_subscription_recurring(
        document,
        projection_months=projection_months,
        monte_carlo_runs=monte_carlo_runs,
        random_seed=random_seed,
    )


# ── Streamlit input editor ─────────────────────────────────────────


_PARAMS_KEY = "ui_calculator_params"
_EDITOR_VERSION_KEY = "ui_calculator_editor_version"


def _input_rows(params: dict[str, float]) -> list[dict[str, Any]]:
    return [
        {
            "Group": spec.group,
            "Variable": spec.label,
            "Value": float(params[spec.key]) * spec.scale,
            "Unit": spec.unit,
            "Description": spec.description,
            "key": spec.key,
        }
        for spec in INPUT_SPECS
    ]


def _params_from_rows(rows: pd.DataFrame) -> tuple[dict[str, float], list[str]]:
    params = default_params()
    warnings: list[str] = []
    for _, row in rows.iterrows():
        key = str(row["key"])
        spec = _spec_by_key(key)
        try:
            value = float(row["Value"])
        except (TypeError, ValueError):
            warnings.append(f"{spec.label}: ignored non-numeric input.")
            continue
        if value < spec.min_value:
            warnings.append(f"{spec.label} raised to minimum {spec.min_value:g}.")
            value = spec.min_value
        params[key] = value / spec.scale
    return params, warnings


def render_input_editor() -> dict[str, float]:
    if _PARAMS_KEY not in st.session_state:
        st.session_state[_PARAMS_KEY] = default_params()
    if _EDITOR_VERSION_KEY not in st.session_state:
        st.session_state[_EDITOR_VERSION_KEY] = 0

    if st.button("Reset to FitTrack defaults", key="ui_calc_reset"):
        st.session_state[_PARAMS_KEY] = default_params()
        st.session_state[_EDITOR_VERSION_KEY] += 1
        st.rerun()

    edited = st.data_editor(
        pd.DataFrame(_input_rows(st.session_state[_PARAMS_KEY])),
        key=f"ui_calc_editor_{st.session_state[_EDITOR_VERSION_KEY]}",
        use_container_width=True,
        hide_index=True,
        disabled=["Group", "Variable", "Unit", "Description", "key"],
        column_order=["Group", "Variable", "Value", "Unit", "Description"],
        column_config={
            "Value": st.column_config.NumberColumn("Value", step=0.1, format="%.4g"),
            "Group": st.column_config.TextColumn("Group", width="small"),
            "Variable": st.column_config.TextColumn("Variable", width="medium"),
            "Unit": st.column_config.TextColumn("Unit", width="medium"),
            "Description": st.column_config.TextColumn("Description", width="large"),
            "key": None,
        },
    )

    params, warnings = _params_from_rows(edited)
    st.session_state[_PARAMS_KEY] = params.copy()
    for message in warnings:
        st.warning(message)

    if params["launch_horizon_months"] > 0 and params["units_per_month_initial"] > 0:
        st.warning(
            "V1 constraint: starting subscribers must be 0 when launch horizon > 0. "
            "Forcing starting subscribers to 0 for the calculation."
        )
        params["units_per_month_initial"] = 0.0

    return params


# ── Display helpers ────────────────────────────────────────────────


def fmt_money(value: float | int | None, digits: int = 0) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"${float(value):,.{digits}f}"


def fmt_number(value: float | int | None, digits: int = 0) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):,.{digits}f}"


def fmt_pct(value: float | int | None, digits: int = 1) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):.{digits}%}"


def render_summary_metrics(summary: SubscriptionRecurringSummary) -> None:
    """Top KPI row mirroring the FitTrack notebook's summary table."""

    def _val(param: Parameter[Any]) -> float | int | None:
        return param.value

    cols = st.columns(4)
    cols[0].metric("LTV", fmt_money(_val(summary.ltv)))
    ratio = _val(summary.ltv_to_cac_ratio)
    cols[1].metric("LTV:CAC", f"{ratio:.1f}x" if ratio is not None else "n/a")
    payback = _val(summary.cac_payback_months)
    cols[2].metric("CAC payback", f"{payback:.1f} mo" if payback is not None else "n/a")
    gm = _val(summary.gross_margin_pct)
    cols[3].metric("Gross margin", fmt_pct(gm))

    cols2 = st.columns(4)
    be = _val(summary.break_even_month)
    cols2[0].metric("Break-even", f"Month {int(be)}" if be is not None else "Not reached")
    co = _val(summary.cash_out_month)
    cols2[1].metric("Cash-out", f"Month {int(co)}" if co is not None else "Survives")
    rw = _val(summary.runway_months)
    cols2[2].metric("Runway", f"{rw:.1f} mo" if rw is not None else "n/a")
    cols2[3].metric("Ending cash", fmt_money(_val(summary.ending_cash)))

    cols3 = st.columns(4)
    cols3[0].metric("Min capital required", fmt_money(_val(summary.minimum_capital_required)))
    cols3[1].metric("Funding gap to break-even", fmt_money(_val(summary.funding_gap_to_break_even)))
    cols3[2].metric("Target buffer capital", fmt_money(_val(summary.target_buffer_capital)))
    bm = _val(summary.median_burn_multiple)
    cols3[3].metric("Median burn multiple", f"{bm:.2f}" if bm is not None else "n/a")


def monthly_dataframe(result: BusinessDocument) -> pd.DataFrame:
    if result.computed is None:
        return pd.DataFrame()
    sr = result.computed.subscription_recurring
    if sr is None or not sr.monthly_rows:
        return pd.DataFrame()
    return pd.DataFrame([row.model_dump() for row in sr.monthly_rows])
