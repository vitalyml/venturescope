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
    ConfidenceLabel,
    CoreSchema,
    CustomerDynamics,
    Formula,
    FormulaComponent,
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
    confidence: ConfidenceLabel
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
        confidence="high",
        valid_range=(7.99, 12.99),
        currency=CURRENCY_DEFAULT,
        description="Monthly subscription price.",
    ),
    InputSpec(
        key="units_per_month_initial",
        group="Revenue",
        label="Starting subscribers",
        unit="subscribers",
        confidence="high",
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
        confidence="high",
        description="Flat monthly organic adds. 0 means pure paid acquisition.",
    ),
    InputSpec(
        key="variable_cost_per_unit",
        group="Revenue",
        label="Variable cost / subscriber",
        unit="USD / subscriber / month",
        confidence="high",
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
        confidence="medium",
        valid_range=(18.0, 45.0),
        currency=CURRENCY_DEFAULT,
        description="Blended paid CAC across channels.",
    ),
    InputSpec(
        key="monthly_churn_rate",
        group="Customer dynamics",
        label="Monthly churn",
        unit="% / month",
        confidence="medium",
        valid_range=(5.0, 15.0),
        description="Share of subscribers cancelling per month.",
    ),
    # ── Monthly OPEX (single scalar per group) ──────────────────────
    InputSpec(
        key="opex_salaries_monthly",
        group="Monthly OPEX",
        label="Salaries",
        unit="USD / month",
        confidence="high",
        valid_range=(800.0, 4_000.0),
        currency=CURRENCY_DEFAULT,
        description="Founder draw and any payroll.",
    ),
    InputSpec(
        key="opex_rent_utilities_monthly",
        group="Monthly OPEX",
        label="Rent and utilities",
        unit="USD / month",
        confidence="high",
        currency=CURRENCY_DEFAULT,
        description="Workspace, internet, mobile.",
    ),
    InputSpec(
        key="opex_marketing_monthly",
        group="Monthly OPEX",
        label="Marketing",
        unit="USD / month",
        confidence="medium",
        valid_range=(3_000.0, 7_000.0),
        currency=CURRENCY_DEFAULT,
        description="Paid acquisition budget. Drives new_paid = marketing / CAC.",
    ),
    InputSpec(
        key="opex_other_monthly",
        group="Monthly OPEX",
        label="Other OPEX",
        unit="USD / month",
        confidence="high",
        currency=CURRENCY_DEFAULT,
        description="Accounting, payment admin, insurance.",
    ),
    InputSpec(
        key="fixed_serving_cost_monthly",
        group="Monthly OPEX",
        label="Fixed serving cost",
        unit="USD / month",
        confidence="high",
        currency=CURRENCY_DEFAULT,
        description=(
            "Baseline infra to run the service (cloud minimum, monitoring, base "
            "licenses). Does NOT scale with subscribers — per-user costs go to "
            "Variable cost / subscriber."
        ),
    ),
    # ── Capital and timing ─────────────────────────────────────────
    InputSpec(
        key="capex_initial",
        group="Capital and timing",
        label="Initial CAPEX",
        unit="USD",
        confidence="high",
        valid_range=(8_000.0, 15_000.0),
        currency=CURRENCY_DEFAULT,
        description="One-off pre-launch spend (content, brand, legal, devices).",
    ),
    InputSpec(
        key="founding_capital",
        group="Capital and timing",
        label="Starting capital",
        unit="USD",
        confidence="high",
        valid_range=(40_000.0, 70_000.0),
        currency=CURRENCY_DEFAULT,
        description="Cash on hand before month 1.",
    ),
    InputSpec(
        key="launch_horizon_months",
        group="Capital and timing",
        label="Launch horizon",
        unit="months",
        confidence="high",
        is_int=True,
        description="Pre-revenue months before first paying subscriber.",
    ),
    InputSpec(
        key="target_runway_months",
        group="Capital and timing",
        label="Target runway",
        unit="months",
        confidence="high",
        is_int=True,
        min_value=1.0,
        description="Survival target; used by Monte Carlo target-runway probabilities.",
    ),
    InputSpec(
        key="effective_tax_rate",
        group="Capital and timing",
        label="Effective tax rate",
        unit="%",
        confidence="high",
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
    ``confidence`` хранит метку ``low/medium/high`` (как и в контракте) — UI
    показывает её как есть, без обратного перевода из числа.
    """

    source: str | None = None
    source_ref: str | None = None
    source_refs: tuple[str, ...] = ()
    confidence: ConfidenceLabel | None = None


_EMPTY_PROVENANCE = ParamProvenance()


# ``Formula`` / ``FormulaComponent`` (ADR-0006 §B): подняты в ``contracts/``,
# чтобы лежать в снапшотах. Тот же shape, что был тут локальным dataclass-ом.


def _component_label(component: ParameterComponent) -> str:
    """Лаконичное имя переменной для подстановки в формулу.

    Используется именно ``component.key`` (snake_case-идентификатор), а не
    ``label.value``: ``label`` хранит длинное человекочитаемое описание
    (например, «App store commission on each paid subscription...»), которое
    превращает формулу в нечитаемое полотно текста.
    """
    return component.key


def _component_source_url(component: ParameterComponent) -> str | None:
    """Первый http(s)-URL, прикреплённый к компоненту."""
    atom = component.value
    refs = list(atom.source_refs or ())
    if atom.source_ref:
        refs.append(atom.source_ref)
    for ref in refs:
        if isinstance(ref, str) and ref.startswith(("http://", "https://")):
            return ref
    return None


_AGGREGATION_OPERATORS: dict[ParameterAggregation, str] = {
    ParameterAggregation.SUM: " + ",
    ParameterAggregation.AVERAGE: ", ",
    ParameterAggregation.WEIGHTED_AVERAGE: ", ",
    ParameterAggregation.MIN: ", ",
    ParameterAggregation.MAX: ", ",
}
_AGGREGATION_WRAPPER: dict[ParameterAggregation, str] = {
    ParameterAggregation.AVERAGE: "avg",
    ParameterAggregation.WEIGHTED_AVERAGE: "weighted_avg",
    ParameterAggregation.MIN: "min",
    ParameterAggregation.MAX: "max",
}


def _formula_from_parameter(key: str, param: Parameter[Any] | None) -> Formula | None:
    """Построить раскладку формулы из параметра.

    Три случая (ADR-0006):
    - **Level 1 SUM/AVERAGE**: компоненты + aggregation. Слагаемые/источники
      рендерятся плоско; если у компонента есть собственная Level-2 формула
      (``c.value.formula``), она прицепляется как ``sub_formula`` и раскрывается
      в UI отдельным блоком.
    - **Level 2 на direct-поле**: компонентов нет, но ``param.formula`` заполнен
      (например, ``rent = area × price/m²`` от search-агента). Берём формулу
      напрямую как раскладку поля.
    - **Атом без формулы**: ничего раскладывать — возвращаем ``None``.
    """
    if param is None or param.value is None:
        return None

    if param.formula is not None:
        # Level-2 на direct-поле: формула уже готова, её и показываем.
        return param.formula

    if not param.components or param.aggregation is None:
        return None
    if len(param.components) < 2:
        return None

    components = [
        FormulaComponent(
            label=_component_label(c),
            value=c.value.value if c.value else None,
            unit=c.value.unit if c.value else None,
            source_url=_component_source_url(c),
            sub_formula=c.value.formula if c.value else None,
        )
        for c in param.components
    ]
    separator = _AGGREGATION_OPERATORS.get(param.aggregation, " + ")
    body = separator.join(c.label for c in components)
    wrapper = _AGGREGATION_WRAPPER.get(param.aggregation)
    rhs = f"{wrapper}({body})" if wrapper else body
    return Formula(expression=f"{key} = {rhs}", components=components)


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
        "fixed_serving_cost_monthly": core.fixed_serving_cost_monthly,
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


def current_params(doc: BusinessDocument | None) -> dict[str, float | None]:
    """Текущие значения параметров с учётом правок пользователя.

    Если вкладка Data уже рендерилась в этом ран-сайкле — отдаст актуальные
    значения из ``st.session_state`` (туда их пишет ``render_input_editor``).
    Иначе вернёт seed из документа. Нужна, чтобы вкладка Calculator могла
    читать параметры независимо от того, заходил пользователь во вкладку
    Data или нет.
    """
    cached = st.session_state.get(_PARAMS_KEY)
    if isinstance(cached, dict):
        return {key: cached.get(key) for key in (spec.key for spec in INPUT_SPECS)}
    return params_from_document(doc)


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


def formulas_from_document(doc: BusinessDocument | None) -> dict[str, Formula | None]:
    """Проекция «как получено» на ключи калькулятора.

    Зеркало ``params_from_document``/``provenance_from_document`` по тем же
    путям. Возвращает ``None`` для параметров без раскладки (одиночное
    значение или ручной ввод).
    """
    return {key: _formula_from_parameter(key, param) for key, param in _params_by_key(doc).items()}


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
    confidence: ConfidenceLabel = "high",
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
    "fixed_serving_cost_monthly": "money/month",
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
    confidence: ConfidenceLabel,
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
            region=_scalar_param(REGION_DEFAULT, confidence="high"),
            currency=_scalar_param(CURRENCY_DEFAULT, confidence="high"),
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
            fixed_serving_cost_monthly=_param_from_spec(
                _spec_by_key("fixed_serving_cost_monthly"), p["fixed_serving_cost_monthly"]
            ),
            effective_tax_rate=_param_from_spec(
                _spec_by_key("effective_tax_rate"), p["effective_tax_rate"]
            ),
        ),
        revenue_streams=[
            RevenueStream(
                name=_scalar_param("Monthly subscription", confidence="high"),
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


def _format_source_cell(prov: ParamProvenance) -> str:
    """Markdown для колонки «Source» в строке параметра.

    Приоритет:
    1. ``USER`` + сохранённый web-URL → ``user · [🔗 link](url)``. Пользователь
       подтвердил значение, ранее найденное web-поиском — показываем оба факта.
    2. Есть http(s)-URL — кликабельная ссылка ``[🔗 link](url)``.
    3. URL нет, но известен ``SourceType`` (``USER`` / ``CALCULATED`` /
       ``DEFAULT``) — выводим его в lowercase: ``user``, ``calculated`` и т.д.
    4. Иначе — em-dash placeholder.
    """
    url = _source_url(prov)
    if prov.source == "USER" and url:
        return f"user · [🔗 link]({url})"
    if url:
        return f"[🔗 link]({url})"
    if prov.source:
        return prov.source.lower()
    return "—"


def _format_confidence_cell(prov: ParamProvenance) -> str:
    """Метка уверенности из контракта: ``low`` / ``medium`` / ``high``.

    Защитная коэрция: если ``prov.confidence`` оказался float (например,
    ``ParamProvenance`` сконструирован из legacy-снапшота, который Streamlit
    подхватил из пула до того, как валидатор контракта успел отработать), —
    приводим число к ближайшей метке теми же бакетами, что и контрактный
    валидатор. ``frozen=True`` dataclass-уровневой проверки типов не даёт.
    """
    from venturescope.contracts.parameters import _coerce_confidence_label

    raw = prov.confidence
    if raw is None or raw == "":
        return ""
    try:
        return _coerce_confidence_label(raw) or ""
    except (TypeError, ValueError):
        return ""


def active_currency_from_document(doc: BusinessDocument | None) -> str:
    """Действующая валюта документа; ``USD`` по умолчанию для пустых документов."""
    if doc is None or doc.core is None or doc.core.currency is None:
        return CURRENCY_DEFAULT
    value = doc.core.currency.value
    if isinstance(value, str) and value.strip():
        return value.strip().upper()
    return CURRENCY_DEFAULT


def _localized_unit(unit: str, active_currency: str) -> str:
    """Подменить ``CURRENCY_DEFAULT`` (``USD``) в строке единицы на реальную."""
    if active_currency == CURRENCY_DEFAULT:
        return unit
    return unit.replace(CURRENCY_DEFAULT, active_currency)


def _format_component_value(value: float | None, unit: str | None) -> str:
    """Короткое строковое представление числа компонента в раскладке формулы."""
    if value is None:
        return "n/a"
    abs_value = abs(value)
    if abs_value >= 1000:
        body = f"{value:,.0f}"
    elif abs_value >= 1:
        body = f"{value:,.2f}"
    else:
        body = f"{value:.4g}"
    return f"{body} {unit}" if unit else body


def _render_formula_block(formula: Formula, *, depth: int = 0) -> None:
    """Содержимое экспандера «как получено» — формула + значения компонентов.

    ADR-0006: если у компонента есть собственная ``sub_formula`` (Level-2
    внутри Level-1, например ``equipment = price_per_laptop × team_size``),
    она рендерится с отступом сразу под строкой компонента.
    ``depth`` ограничивает вложенность визуально (формул глубже двух уровней
    в текущей системе не бывает, но защита от регресса дешёвая).
    """
    indent = "    " * depth  # markdown-визуальный отступ для вложенных формул
    st.markdown(f"{indent}`{formula.expression}`")
    for component in formula.components:
        value_text = _format_component_value(component.value, component.unit)
        if component.source_url:
            st.markdown(
                f"{indent}- `{component.label}` = {value_text} · [🔗 link]({component.source_url})"
            )
        else:
            st.markdown(f"{indent}- `{component.label}` = {value_text}")
        if component.sub_formula is not None and depth < 2:
            _render_formula_block(component.sub_formula, depth=depth + 1)


_CAPTION_STYLE = (
    "color: var(--text-color-secondary, #9aa0a6); "
    "font-size: 0.72rem; text-transform: uppercase; "
    "letter-spacing: 0.04em; margin-bottom: 0.2rem;"
)


def _caption(text: str) -> str:
    """Маленькая серая надпись-заголовок над значением колонки."""
    return f"<div style='{_CAPTION_STYLE}'>{text}</div>"


def _render_input_row(
    spec: InputSpec,
    seed_value: float | None,
    prov: ParamProvenance,
    formula: Formula | None,
    *,
    version: int,
    active_currency: str,
) -> tuple[float | None, str | None]:
    """Одна параметр-карточка + опциональный экспандер «breakdown».

    Каждая строка обёрнута в ``st.container(border=True)`` — визуально это
    отдельная карточка с рамкой. Внутри: имя параметра + редактируемое
    значение слева, метаданные (unit / source / confidence) справа с мелкими
    серыми caption'ами над ними, чтобы было видно, что есть что. Экспандер
    «breakdown» сидит внутри той же карточки — наглядно прицеплен к строке.

    Возвращает ``(value_in_storage_scale, warning_or_none)``. ``seed_value``
    отдаётся в storage-масштабе; для отображения умножается на ``spec.scale``,
    после ввода — делится обратно. ``active_currency`` подменяет ``USD`` в
    отображаемой единице для не-USD документов.
    """
    with st.container(border=True):
        cols = st.columns([3, 2, 2.2, 1.4, 1])

        cols[0].markdown(f"**{spec.label}**")
        if spec.description:
            # Пояснение под названием параметра — мелким серым шрифтом, без
            # отдельного caption-лейбла. Дублирует tooltip у number_input, но
            # глаз видит сразу, не нужно тянуться к «?».
            cols[0].markdown(
                f"<div style='color: var(--text-color-secondary, #9aa0a6); "
                f"font-size: 0.78rem; margin-top: -0.4rem;'>{spec.description}</div>",
                unsafe_allow_html=True,
            )

        display_value = _scaled_for_display(seed_value, spec.scale)
        widget_key = f"ui_calc_in_{spec.key}_v{version}"
        common_kwargs: dict[str, Any] = {
            "label": spec.label,
            "key": widget_key,
            "label_visibility": "collapsed",
            "help": spec.description or None,
        }
        if spec.is_int:
            seeded_int = int(round(display_value)) if display_value is not None else None
            raw_input = cols[1].number_input(
                value=seeded_int,
                step=1,
                min_value=int(spec.min_value),
                **common_kwargs,
            )
        else:
            seeded_float = float(display_value) if display_value is not None else None
            raw_input = cols[1].number_input(
                value=seeded_float,
                step=0.1,
                min_value=float(spec.min_value),
                format="%.4g",
                **common_kwargs,
            )

        # ВАЖНО: caption и значение рендерим РАЗДЕЛЬНО. ``unsafe_allow_html=True``
        # в одном вызове ломает markdown-ссылку соседнего текста (Streamlit
        # перестаёт парсить ``[label](url)`` рядом с raw HTML).
        cols[2].markdown(_caption("unit"), unsafe_allow_html=True)
        cols[2].markdown(_localized_unit(spec.unit, active_currency))
        cols[3].markdown(_caption("source"), unsafe_allow_html=True)
        cols[3].markdown(_format_source_cell(prov))
        cols[4].markdown(_caption("conf."), unsafe_allow_html=True)
        cols[4].markdown(_format_confidence_cell(prov) or "—")

        warning: str | None = None
        final_value: float | None
        if raw_input is None:
            final_value = None
        else:
            try:
                numeric = float(raw_input)
            except (TypeError, ValueError):
                warning = f"{spec.label}: ignored non-numeric input."
                final_value = None
            else:
                if numeric < spec.min_value:
                    warning = f"{spec.label} raised to minimum {spec.min_value:g}."
                    numeric = spec.min_value
                final_value = numeric / spec.scale

        if formula is not None:
            with st.expander("breakdown", expanded=False):
                _render_formula_block(formula)

    return final_value, warning


def render_input_editor(
    initial_params: dict[str, float | None],
    *,
    provenance: dict[str, ParamProvenance] | None = None,
    formulas: dict[str, Formula | None] | None = None,
    active_currency: str = CURRENCY_DEFAULT,
    source_fingerprint: str | None = None,
) -> dict[str, float | None]:
    """Карточный редактор параметров калькулятора.

    Каждый параметр рендерится отдельной строкой (имя | редактируемое значение |
    единица | source | confidence). Под строкой — `st.expander «как получено»`,
    свёрнутый по умолчанию, если для параметра доступна раскладка формулы
    (``formulas[key] is not None``).

    ``active_currency`` подменяет ``USD`` (значение по умолчанию в ``INPUT_SPECS``)
    на реальную валюту документа в отображаемой строке единицы.

    ``initial_params`` пересевает виджеты при первом рендере и каждый раз, когда
    ``source_fingerprint`` меняется (новая SchemaSnapshot из диалога). Между
    пересевами правки пользователя сохраняются — каждый виджет хранит своё
    значение в `st.session_state` по ключу с версией.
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

    # Скрываем +/- степперы у `st.number_input`. CSS-инъекция один раз на
    # рендер всей вкладки; data-testid у этих кнопок стабилен в Streamlit 1.30+.
    st.markdown(
        """
        <style>
        [data-testid="stNumberInputStepUp"],
        [data-testid="stNumberInputStepDown"] { display: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    version = st.session_state[_EDITOR_VERSION_KEY]
    seed = st.session_state[_PARAMS_KEY]
    prov_map = provenance or {}
    formula_map = formulas or {}

    groups: dict[str, list[InputSpec]] = {}
    for spec in INPUT_SPECS:
        groups.setdefault(spec.group, []).append(spec)

    params: dict[str, float | None] = {}
    warnings: list[str] = []
    for group_name, specs in groups.items():
        st.markdown(f"##### {group_name}")
        for spec in specs:
            value, warning = _render_input_row(
                spec,
                seed.get(spec.key),
                prov_map.get(spec.key, _EMPTY_PROVENANCE),
                formula_map.get(spec.key),
                version=version,
                active_currency=active_currency,
            )
            params[spec.key] = value
            if warning:
                warnings.append(warning)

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

    # Сохраняем актуальные значения, чтобы при следующем rerun без смены
    # fingerprint виджеты пересевались уже от текущего, а не от исходного seed.
    st.session_state[_PARAMS_KEY] = dict(params)

    # Кнопки управления сидят внизу: после редактирования всех карточек
    # пользователь видит «Reload from dialog» / «Clear all» прямо под последней
    # строкой — не надо скроллить вверх.
    st.markdown("")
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
