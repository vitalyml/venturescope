"""Build a BusinessDocument from edited scalar inputs and run the calculator.

Inputs are seeded from the latest dialog SchemaSnapshot (when available); any
field the dialog has not produced is left empty for the user to fill manually.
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
    confidence: float
    valid_range: tuple[float, float] | None = None
    scale: float = 1.0
    min_value: float = 0.0
    description: str = ""
    is_int: bool = False
    currency: str | None = None


CURRENCY_DEFAULT = "USD"
REGION_DEFAULT = "US"


INPUT_SPECS: list[InputSpec] = [
    # ── Revenue stream ──────────────────────────────────────────────
    InputSpec(
        key="price_per_unit",
        group="Revenue",
        label="Price per subscriber",
        unit="USD / subscriber / month",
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
        confidence=0.90,
        description="Flat monthly organic adds. 0 means pure paid acquisition.",
    ),
    InputSpec(
        key="variable_cost_per_unit",
        group="Revenue",
        label="Variable cost / subscriber",
        unit="USD / subscriber / month",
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
        confidence=0.70,
        valid_range=(5.0, 15.0),
        description="Share of subscribers cancelling per month.",
    ),
    # ── Monthly OPEX (single scalar per group) ──────────────────────
    InputSpec(
        key="opex_salaries_monthly",
        group="Monthly OPEX",
        label="Salaries",
        unit="USD / month",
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
        confidence=0.90,
        currency=CURRENCY_DEFAULT,
        description="Workspace, internet, mobile.",
    ),
    InputSpec(
        key="opex_marketing_monthly",
        group="Monthly OPEX",
        label="Marketing",
        unit="USD / month",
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
        confidence=0.85,
        is_int=True,
        description="Pre-revenue months before first paying subscriber.",
    ),
    InputSpec(
        key="target_runway_months",
        group="Capital and timing",
        label="Target runway",
        unit="months",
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
        confidence=0.80,
        valid_range=(15.0, 27.0),
        description="Tax applied only on positive monthly gross profit.",
    ),
]


def empty_params() -> dict[str, float | None]:
    return {spec.key: None for spec in INPUT_SPECS}


def _param_value_or_none(param: Parameter[Any] | None) -> float | None:
    if param is None or param.value is None or param.status == ParameterStatus.MISSING:
        return None
    try:
        return float(param.value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class ParamProvenance:
    """Provenance of one seeded calculator input, projected from its Parameter.

    Carries the metadata the calculator itself does not need but the inputs
    table should show: where each number came from and how confident it is.
    """

    source: str | None = None
    source_ref: str | None = None
    source_refs: tuple[str, ...] = ()
    confidence: float | None = None


_EMPTY_PROVENANCE = ParamProvenance()


def _params_by_key(doc: BusinessDocument | None) -> dict[str, Parameter[Any] | None]:
    """Map each calculator input key to its Parameter in the document (or None).

    Single source of truth for the schema-path → input-key projection so values
    and provenance never drift apart.
    """
    if doc is None:
        return {spec.key: None for spec in INPUT_SPECS}

    core = doc.core
    rs = doc.revenue_streams[0] if doc.revenue_streams else None
    cd = doc.customer_dynamics
    return {
        "price_per_unit": rs.price_per_unit if rs else None,
        "units_per_month_initial": rs.units_per_month_initial if rs else None,
        "organic_new_subscribers_per_month": (rs.organic_new_subscribers_per_month if rs else None),
        "variable_cost_per_unit": rs.variable_cost_per_unit if rs else None,
        "acquisition_cost_per_customer": cd.acquisition_cost_per_customer if cd else None,
        "monthly_churn_rate": cd.monthly_churn_rate if cd else None,
        "opex_salaries_monthly": core.opex_salaries_monthly,
        "opex_rent_utilities_monthly": core.opex_rent_utilities_monthly,
        "opex_marketing_monthly": core.opex_marketing_monthly,
        "opex_other_monthly": core.opex_other_monthly,
        "capex_initial": core.capex_initial,
        "founding_capital": core.founding_capital,
        "launch_horizon_months": core.launch_horizon_months,
        "target_runway_months": core.target_runway_months,
        "effective_tax_rate": core.effective_tax_rate,
    }


def params_from_document(doc: BusinessDocument | None) -> dict[str, float | None]:
    """Project a BusinessDocument onto the calculator input keys (values only).

    Missing parameters (status=MISSING or value=None) come back as None so the
    UI can render empty cells; the user can then fill them manually.
    """
    return {key: _param_value_or_none(param) for key, param in _params_by_key(doc).items()}


def _collect_param_urls(param: Parameter[Any]) -> tuple[str | None, tuple[str, ...]]:
    """Gather every URL backing this parameter — top-level first, then drill into
    components. CALCULATED aggregates carry ``planner:component_composer`` at the
    top level and keep the real URLs on ``components[*].value.source_refs``; this
    walker surfaces them so the calculator's Source column isn't empty for them.

    Returns ``(primary_ref, refs_tuple)``. The primary ref is preserved for the
    legacy ``ParamProvenance.source_ref`` field; the tuple is the full ordered,
    de-duplicated list used by ``_source_url`` to pick a clickable URL.
    """
    ordered: list[str] = []
    seen: set[str] = set()

    def _push(candidate: str | None) -> None:
        if not isinstance(candidate, str) or candidate in seen:
            return
        seen.add(candidate)
        ordered.append(candidate)

    for ref in param.source_refs or ():
        _push(ref)
    _push(param.source_ref)
    for component in param.components or ():
        atom = component.value
        for ref in atom.source_refs or ():
            _push(ref)
        _push(atom.source_ref)

    primary = (
        param.source_ref if isinstance(param.source_ref, str) else (ordered[0] if ordered else None)
    )
    return primary, tuple(ordered)


def _provenance_of(param: Parameter[Any] | None) -> ParamProvenance:
    if param is None or param.value is None or param.status == ParameterStatus.MISSING:
        return _EMPTY_PROVENANCE
    source = (
        param.source.value
        if isinstance(param.source, SourceType)
        else (str(param.source) if param.source is not None else None)
    )
    primary_ref, refs = _collect_param_urls(param)
    return ParamProvenance(
        source=source,
        source_ref=primary_ref,
        source_refs=refs,
        confidence=param.confidence,
    )


def provenance_from_document(doc: BusinessDocument | None) -> dict[str, ParamProvenance]:
    """Project per-input provenance (source, URLs, confidence) from the document.

    Mirrors ``params_from_document`` over the same key mapping. Empty provenance
    for any input the dialog has not filled.
    """
    return {key: _provenance_of(param) for key, param in _params_by_key(doc).items()}


def missing_input_specs(params: dict[str, float | None]) -> list[InputSpec]:
    return [spec for spec in INPUT_SPECS if params.get(spec.key) is None]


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
    "monthly_churn_rate": "percent",
    "effective_tax_rate": "percent",
    "launch_horizon_months": "month",
    "target_runway_months": "month",
    "units_per_month_initial": "active subscribers",
    "organic_new_subscribers_per_month": "subscribers/month",
    "capex_initial": "money",
    "founding_capital": "money",
    "opex_salaries_monthly": "money/month",
    "opex_rent_utilities_monthly": "money/month",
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
    params: dict[str, float | None],
    *,
    projection_months: int,
    monte_carlo_runs: int,
    random_seed: int,
) -> BusinessDocument:
    """Build the document and run the calculator.

    Not cached: ``@st.cache_data`` rejects ``BusinessDocument`` returns, and
    the calculator is fast enough (~1–3 s with default Monte Carlo runs).
    """
    missing = missing_input_specs(params)
    if missing:
        raise ValueError("Missing required inputs: " + ", ".join(spec.label for spec in missing))
    complete: dict[str, float] = {
        key: float(value) for key, value in params.items() if value is not None
    }
    document = build_document(complete)
    return calculate_subscription_recurring(
        document,
        projection_months=projection_months,
        monte_carlo_runs=monte_carlo_runs,
        random_seed=random_seed,
    )


# ── Streamlit input editor ─────────────────────────────────────────


_PARAMS_KEY = "ui_calculator_params"
_EDITOR_VERSION_KEY = "ui_calculator_editor_version"
_SOURCE_FINGERPRINT_KEY = "ui_calculator_source_fingerprint"


def _scaled_for_display(value: float | None, scale: float) -> float | None:
    if value is None:
        return None
    return float(value) * scale


def _source_url(prov: ParamProvenance) -> str | None:
    """Primary http(s) URL backing this value, if any."""
    refs = list(prov.source_refs) or ([prov.source_ref] if prov.source_ref else [])
    for ref in refs:
        if isinstance(ref, str) and ref.startswith(("http://", "https://")):
            return ref
    return None


def _format_source_cell(prov: ParamProvenance) -> str | None:
    """Source cell for the LinkColumn: a clickable URL, or empty.

    Non-URL provenance (user/dialog answers, defaults) renders blank here — the
    Confidence column still marks those rows as gathered values, while purely
    manual table entries stay blank in both columns.
    """
    return _source_url(prov)


def _format_confidence_cell(prov: ParamProvenance) -> str:
    if prov.confidence is None:
        return ""
    return f"{prov.confidence * 100:.0f}%"


def _input_rows(
    params: dict[str, float | None],
    provenance: dict[str, ParamProvenance] | None = None,
) -> list[dict[str, Any]]:
    prov_map = provenance or {}
    return [
        {
            "Group": spec.group,
            "Variable": spec.label,
            "Value": _scaled_for_display(params.get(spec.key), spec.scale),
            "Confidence": _format_confidence_cell(prov_map.get(spec.key, _EMPTY_PROVENANCE)),
            "Source": _format_source_cell(prov_map.get(spec.key, _EMPTY_PROVENANCE)),
            "Unit": spec.unit,
            "Description": spec.description,
            "key": spec.key,
        }
        for spec in INPUT_SPECS
    ]


def _params_from_rows(rows: pd.DataFrame) -> tuple[dict[str, float | None], list[str]]:
    params: dict[str, float | None] = empty_params()
    warnings: list[str] = []
    for _, row in rows.iterrows():
        key = str(row["key"])
        spec = _spec_by_key(key)
        raw = row["Value"]
        if raw is None or (isinstance(raw, float) and math.isnan(raw)) or raw == "":
            params[key] = None
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            warnings.append(f"{spec.label}: ignored non-numeric input.")
            params[key] = None
            continue
        if value < spec.min_value:
            warnings.append(f"{spec.label} raised to minimum {spec.min_value:g}.")
            value = spec.min_value
        params[key] = value / spec.scale
    return params, warnings


def render_input_editor(
    initial_params: dict[str, float | None],
    *,
    provenance: dict[str, ParamProvenance] | None = None,
    source_fingerprint: str | None = None,
) -> dict[str, float | None]:
    """Render the editable inputs table.

    ``initial_params`` seeds the table on first render and whenever
    ``source_fingerprint`` changes (e.g. a new SchemaSnapshot from the dialog).
    User edits between reseeds are preserved.

    ``provenance`` adds read-only Source / Confidence columns describing where
    each seeded value came from. It is derived from the same document as
    ``initial_params`` (constant per ``source_fingerprint``), so it never churns
    the editor's identity between edits — only ``Value`` is editable.
    """
    if (
        _PARAMS_KEY not in st.session_state
        or st.session_state.get(_SOURCE_FINGERPRINT_KEY) != source_fingerprint
    ):
        st.session_state[_PARAMS_KEY] = dict(initial_params)
        st.session_state[_SOURCE_FINGERPRINT_KEY] = source_fingerprint
        st.session_state[_EDITOR_VERSION_KEY] = st.session_state.get(_EDITOR_VERSION_KEY, 0) + 1
    if _EDITOR_VERSION_KEY not in st.session_state:
        st.session_state[_EDITOR_VERSION_KEY] = 0

    cols = st.columns([1, 1, 4])
    with cols[0]:
        if st.button("Reload from dialog", key="ui_calc_reload"):
            st.session_state[_PARAMS_KEY] = dict(initial_params)
            st.session_state[_EDITOR_VERSION_KEY] += 1
            st.rerun()
    with cols[1]:
        if st.button("Clear all", key="ui_calc_clear"):
            st.session_state[_PARAMS_KEY] = empty_params()
            st.session_state[_EDITOR_VERSION_KEY] += 1
            st.rerun()

    edited = st.data_editor(
        pd.DataFrame(_input_rows(st.session_state[_PARAMS_KEY], provenance)),
        key=f"ui_calc_editor_{st.session_state[_EDITOR_VERSION_KEY]}",
        use_container_width=True,
        hide_index=True,
        disabled=["Group", "Variable", "Confidence", "Source", "Unit", "Description", "key"],
        column_order=["Group", "Variable", "Value", "Confidence", "Source", "Unit", "Description"],
        column_config={
            "Value": st.column_config.NumberColumn("Value", step=0.1, format="%.4g"),
            "Confidence": st.column_config.TextColumn(
                "Confidence",
                width="small",
                help=(
                    "Confidence of the value gathered by the dialog / search. "
                    "Empty for values entered manually here."
                ),
            ),
            "Source": st.column_config.LinkColumn(
                "Source",
                width="small",
                help=(
                    "Source URL for the value (click to open). Empty for values "
                    "provided in the dialog or typed here manually."
                ),
            ),
            "Group": st.column_config.TextColumn("Group", width="small"),
            "Variable": st.column_config.TextColumn("Variable", width="medium"),
            "Unit": st.column_config.TextColumn("Unit", width="medium"),
            "Description": st.column_config.TextColumn("Description", width="large"),
            "key": None,
        },
    )

    params, warnings = _params_from_rows(edited)
    for message in warnings:
        st.warning(message)

    launch = params.get("launch_horizon_months")
    units = params.get("units_per_month_initial")
    if launch is not None and units is not None and launch > 0 and units > 0:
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
