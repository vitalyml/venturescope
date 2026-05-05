"""Deterministic base-case calculator for subscription-recurring businesses."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, TypeVar

from venturescope.contracts import (
    BusinessDocument,
    BusinessSchemaPatch,
    CalculationContext,
    CalculatorRunStatus,
    FieldPatch,
    Parameter,
    ParameterStatus,
    SchemaActor,
    SourceType,
    SubscriptionRecurringComputed,
    SubscriptionRecurringInputUsed,
    SubscriptionRecurringMonthlyRow,
    SubscriptionRecurringSummary,
    SubscriptionRecurringTiming,
    apply_schema_patch,
    combine_confidences,
)

CALCULATOR_VERSION = "subscription_recurring:v1"
MAX_PROJECTION_MONTHS = 60
CHURN_RETENTION_TOLERANCE = 1e-6

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class _InputValue:
    path: str
    parameter: Parameter[Any]
    value: float


@dataclass(frozen=True, slots=True)
class _Inputs:
    currency: str
    price_per_unit: _InputValue
    subscribers_initial: _InputValue
    variable_cost_per_unit: _InputValue
    growth_rate_monthly: _InputValue
    churn_rate_monthly: _InputValue
    cac: _InputValue | None
    opex_salaries: _InputValue
    opex_rent_utilities: _InputValue
    opex_software_tools: _InputValue
    opex_marketing: _InputValue
    opex_other: _InputValue
    founding_capital: _InputValue
    capex_initial: _InputValue
    effective_tax_rate: _InputValue | None
    used_parameters: list[_InputValue]


def calculate_subscription_recurring(
    document: BusinessDocument,
    *,
    projection_months: int,
    monte_carlo_runs: int,
    random_seed: int,
) -> BusinessDocument:
    """Calculate deterministic subscription-recurring projections.

    `monte_carlo_runs` and `random_seed` are accepted and recorded now so the
    public API does not change when stochastic analysis is added in the next
    implementation step.
    """

    started_at = perf_counter()
    errors: list[str] = []
    warnings: list[str] = []

    _validate_runtime_settings(
        projection_months=projection_months,
        monte_carlo_runs=monte_carlo_runs,
        random_seed=random_seed,
        errors=errors,
    )

    inputs = _collect_inputs(document, errors=errors, warnings=warnings)
    if errors or inputs is None:
        computed = _blocked_result(
            document=document,
            projection_months=projection_months,
            monte_carlo_runs=monte_carlo_runs,
            random_seed=random_seed,
            errors=errors,
            warnings=warnings,
            started_at=started_at,
        )
        return _apply_computed(document, computed)

    if len(document.revenue_streams) > 1:
        warnings.append(
            "subscription_recurring V1 calculated revenue_streams[0] only; "
            "additional revenue streams were ignored."
        )

    base_started_at = perf_counter()
    rows = _build_monthly_rows(inputs, projection_months)
    base_elapsed_ms = _elapsed_ms(base_started_at)
    summary = _build_summary(inputs, rows)

    # TODO: add tornado and Monte Carlo analysis in the next implementation step.
    warnings.append("Tornado and Monte Carlo analysis are not implemented in this step.")

    computed = SubscriptionRecurringComputed(
        status=CalculatorRunStatus.SUCCESS,
        calculation_context=CalculationContext(
            calculator_version=CALCULATOR_VERSION,
            input_revision=document.input_revision,
            projection_months=projection_months,
            monte_carlo_runs=monte_carlo_runs,
            random_seed=random_seed,
            # TODO: fetch FX rates by API when mixed-currency support is implemented.
            fx_rate_refs=[],
            warnings=warnings,
        ),
        inputs_used=_inputs_used(inputs.used_parameters),
        summary=summary,
        monthly_rows=rows,
        warnings=warnings,
        timing=SubscriptionRecurringTiming(
            base_case_elapsed_ms=base_elapsed_ms,
            tornado_elapsed_ms=None,
            monte_carlo_elapsed_ms=None,
            total_elapsed_ms=_elapsed_ms(started_at),
        ),
    )
    return _apply_computed(document, computed)


def _validate_runtime_settings(
    *,
    projection_months: int,
    monte_carlo_runs: int,
    random_seed: int,
    errors: list[str],
) -> None:
    if not 1 <= projection_months <= MAX_PROJECTION_MONTHS:
        errors.append("projection_months must be between 1 and 60.")
    if monte_carlo_runs < 0:
        errors.append("monte_carlo_runs must be zero or positive.")
    if random_seed < 0:
        errors.append("random_seed must be zero or positive.")


def _collect_inputs(
    document: BusinessDocument,
    *,
    errors: list[str],
    warnings: list[str],
) -> _Inputs | None:
    if document.customer_dynamics is None:
        errors.append("customer_dynamics is required for subscription_recurring calculation.")
        return None

    stream = document.revenue_streams[0]
    customer_dynamics = document.customer_dynamics
    required = [
        _required_float(
            "revenue_streams[0].price_per_unit",
            stream.price_per_unit,
            errors=errors,
            is_money=True,
        ),
        _required_float(
            "revenue_streams[0].units_per_month_initial",
            stream.units_per_month_initial,
            errors=errors,
        ),
        _required_float(
            "revenue_streams[0].variable_cost_per_unit",
            stream.variable_cost_per_unit,
            errors=errors,
            is_money=True,
        ),
        _required_float(
            "revenue_streams[0].growth_rate_monthly",
            stream.growth_rate_monthly,
            errors=errors,
        ),
        _required_float(
            "core.opex_salaries_monthly",
            document.core.opex_salaries_monthly,
            errors=errors,
            warnings=warnings,
            is_money=True,
            requires_components=True,
        ),
        _required_float(
            "core.opex_rent_utilities_monthly",
            document.core.opex_rent_utilities_monthly,
            errors=errors,
            is_money=True,
        ),
        _required_float(
            "core.opex_software_tools_monthly",
            document.core.opex_software_tools_monthly,
            errors=errors,
            is_money=True,
        ),
        _required_float(
            "core.opex_marketing_monthly",
            document.core.opex_marketing_monthly,
            errors=errors,
            warnings=warnings,
            is_money=True,
            requires_components=True,
        ),
        _required_float(
            "core.opex_other_monthly",
            document.core.opex_other_monthly,
            errors=errors,
            warnings=warnings,
            is_money=True,
            requires_components=True,
        ),
        _required_float(
            "core.founding_capital",
            document.core.founding_capital,
            errors=errors,
            is_money=True,
        ),
        _required_float(
            "core.capex_initial",
            document.core.capex_initial,
            errors=errors,
            warnings=warnings,
            is_money=True,
            requires_components=True,
        ),
    ]

    if any(value is None for value in required):
        return None

    price_per_unit = required[0]
    subscribers_initial = required[1]
    variable_cost_per_unit = required[2]
    growth_rate_monthly = required[3]
    opex_salaries = required[4]
    opex_rent_utilities = required[5]
    opex_software_tools = required[6]
    opex_marketing = required[7]
    opex_other = required[8]
    founding_capital = required[9]
    capex_initial = required[10]

    assert price_per_unit is not None
    assert subscribers_initial is not None
    assert variable_cost_per_unit is not None
    assert growth_rate_monthly is not None
    assert opex_salaries is not None
    assert opex_rent_utilities is not None
    assert opex_software_tools is not None
    assert opex_marketing is not None
    assert opex_other is not None
    assert founding_capital is not None
    assert capex_initial is not None

    _validate_non_negative(price_per_unit, errors)
    _validate_non_negative(subscribers_initial, errors)
    _validate_non_negative(variable_cost_per_unit, errors)
    _validate_non_negative(growth_rate_monthly, errors)
    _validate_non_negative(opex_salaries, errors)
    _validate_non_negative(opex_rent_utilities, errors)
    _validate_non_negative(opex_software_tools, errors)
    _validate_non_negative(opex_marketing, errors)
    _validate_non_negative(opex_other, errors)
    _validate_non_negative(founding_capital, errors)
    _validate_non_negative(capex_initial, errors)

    churn_rate_monthly = _resolve_churn(customer_dynamics, errors=errors)
    if churn_rate_monthly is not None:
        _validate_fraction(churn_rate_monthly, errors)

    cac: _InputValue | None = None
    if opex_marketing.value > 0:
        cac = _required_float(
            "customer_dynamics.acquisition_cost_per_customer",
            customer_dynamics.acquisition_cost_per_customer,
            errors=errors,
            is_money=True,
        )
        if cac is not None:
            if cac.value <= 0:
                errors.append(
                    "customer_dynamics.acquisition_cost_per_customer must be greater than zero "
                    "when core.opex_marketing_monthly is greater than zero."
                )
    else:
        optional_cac = _optional_float(
            "customer_dynamics.acquisition_cost_per_customer",
            customer_dynamics.acquisition_cost_per_customer,
            errors=errors,
            is_money=True,
        )
        if optional_cac is not None:
            if optional_cac.value < 0:
                errors.append(
                    "customer_dynamics.acquisition_cost_per_customer must be non-negative."
                )
            elif optional_cac.value > 0:
                cac = optional_cac

    effective_tax_rate = _optional_float(
        "core.effective_tax_rate",
        document.core.effective_tax_rate,
        errors=errors,
    )
    if effective_tax_rate is None:
        warnings.append(
            "core.effective_tax_rate is missing; calculation is pre-tax. "
            "No tax-rate default was inserted."
        )
    else:
        _validate_fraction(effective_tax_rate, errors)

    currency = _single_currency(
        [
            price_per_unit,
            variable_cost_per_unit,
            opex_salaries,
            opex_rent_utilities,
            opex_software_tools,
            opex_marketing,
            opex_other,
            founding_capital,
            capex_initial,
            cac,
        ],
        errors=errors,
    )

    if errors or churn_rate_monthly is None or currency is None:
        return None

    used_parameters = [
        price_per_unit,
        subscribers_initial,
        variable_cost_per_unit,
        growth_rate_monthly,
        churn_rate_monthly,
        opex_salaries,
        opex_rent_utilities,
        opex_software_tools,
        opex_marketing,
        opex_other,
        founding_capital,
        capex_initial,
    ]
    if cac is not None:
        used_parameters.append(cac)
    if effective_tax_rate is not None:
        used_parameters.append(effective_tax_rate)

    return _Inputs(
        currency=currency,
        price_per_unit=price_per_unit,
        subscribers_initial=subscribers_initial,
        variable_cost_per_unit=variable_cost_per_unit,
        growth_rate_monthly=growth_rate_monthly,
        churn_rate_monthly=churn_rate_monthly,
        cac=cac,
        opex_salaries=opex_salaries,
        opex_rent_utilities=opex_rent_utilities,
        opex_software_tools=opex_software_tools,
        opex_marketing=opex_marketing,
        opex_other=opex_other,
        founding_capital=founding_capital,
        capex_initial=capex_initial,
        effective_tax_rate=effective_tax_rate,
        used_parameters=used_parameters,
    )


def _required_float(
    path: str,
    parameter: Parameter[Any],
    *,
    errors: list[str],
    warnings: list[str] | None = None,
    is_money: bool = False,
    requires_components: bool = False,
) -> _InputValue | None:
    input_value = _parameter_to_float(path, parameter, errors=errors)
    _validate_parameter_quality(
        path,
        parameter,
        errors=errors,
        warnings=warnings,
        is_required=True,
        is_money=is_money,
        requires_components=requires_components,
    )
    return input_value


def _optional_float(
    path: str,
    parameter: Parameter[Any],
    *,
    errors: list[str],
    is_money: bool = False,
) -> _InputValue | None:
    if parameter.value is None or parameter.status == ParameterStatus.MISSING:
        return None
    input_value = _parameter_to_float(path, parameter, errors=errors)
    _validate_parameter_quality(
        path,
        parameter,
        errors=errors,
        warnings=None,
        is_required=False,
        is_money=is_money,
        requires_components=False,
    )
    return input_value


def _parameter_to_float(
    path: str,
    parameter: Parameter[Any],
    *,
    errors: list[str],
) -> _InputValue | None:
    if parameter.value is None:
        errors.append(f"{path} is required.")
        return None
    try:
        value = float(parameter.value)
    except (TypeError, ValueError):
        errors.append(f"{path} must be numeric.")
        return None
    return _InputValue(path=path, parameter=parameter, value=value)


def _validate_parameter_quality(
    path: str,
    parameter: Parameter[Any],
    *,
    errors: list[str],
    warnings: list[str] | None,
    is_required: bool,
    is_money: bool,
    requires_components: bool,
) -> None:
    if is_required and parameter.status == ParameterStatus.MISSING:
        errors.append(f"{path} is missing.")
    if (
        parameter.status == ParameterStatus.FALLBACK_DEFAULT
        or parameter.source == SourceType.DEFAULT
    ):
        errors.append(f"{path} uses a default value; explicit planner input is required.")
    if parameter.source is None:
        errors.append(f"{path} is missing source metadata.")
    if parameter.confidence is None:
        errors.append(f"{path} is missing confidence.")
    if is_money and parameter.currency is None:
        errors.append(f"{path} is missing currency.")

    numeric_value = _safe_float(parameter.value)
    if (
        requires_components
        and numeric_value is not None
        and numeric_value > 0
        and not parameter.components
        and parameter.source in {SourceType.USER, SourceType.DEFAULT}
    ):
        errors.append(f"{path} is an unexplained aggregate and requires components.")

    if (
        requires_components
        and warnings is not None
        and numeric_value is not None
        and numeric_value > 0
        and not parameter.components
        and parameter.source in {SourceType.DOCUMENT, SourceType.WEB}
        and not parameter.source_ref
    ):
        warnings.append(f"{path} has no component breakdown and no source_ref.")


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _resolve_churn(
    customer_dynamics: Any,
    *,
    errors: list[str],
) -> _InputValue | None:
    churn = customer_dynamics.monthly_churn_rate
    retention = customer_dynamics.monthly_retention_rate
    churn_value = _optional_float(
        "customer_dynamics.monthly_churn_rate",
        churn,
        errors=errors,
    )
    retention_value = _optional_float(
        "customer_dynamics.monthly_retention_rate",
        retention,
        errors=errors,
    )

    if churn_value is None and retention_value is None:
        errors.append(
            "customer_dynamics.monthly_churn_rate or "
            "customer_dynamics.monthly_retention_rate is required."
        )
        return None

    if churn_value is not None and retention_value is not None:
        implied_churn = 1.0 - retention_value.value
        if abs(churn_value.value - implied_churn) > CHURN_RETENTION_TOLERANCE:
            errors.append(
                "customer_dynamics.monthly_churn_rate conflicts with "
                "customer_dynamics.monthly_retention_rate."
            )
        return churn_value

    if churn_value is not None:
        return churn_value

    assert retention_value is not None
    return _InputValue(
        path="customer_dynamics.monthly_churn_rate",
        parameter=retention_value.parameter,
        value=1.0 - retention_value.value,
    )


def _validate_non_negative(input_value: _InputValue, errors: list[str]) -> None:
    if input_value.value < 0:
        errors.append(f"{input_value.path} must be non-negative.")


def _validate_fraction(input_value: _InputValue, errors: list[str]) -> None:
    if not 0.0 <= input_value.value <= 1.0:
        errors.append(f"{input_value.path} must be between 0 and 1.")


def _single_currency(values: list[_InputValue | None], *, errors: list[str]) -> str | None:
    currencies = {
        input_value.parameter.currency
        for input_value in values
        if input_value is not None and input_value.parameter.currency is not None
    }
    if not currencies:
        return None
    if len(currencies) > 1:
        errors.append(f"money inputs use mixed currencies: {', '.join(sorted(currencies))}.")
        return None
    return next(iter(currencies))


def _build_monthly_rows(
    inputs: _Inputs,
    projection_months: int,
) -> list[SubscriptionRecurringMonthlyRow]:
    rows: list[SubscriptionRecurringMonthlyRow] = []
    subscribers_start = inputs.subscribers_initial.value
    cash_balance = inputs.founding_capital.value - inputs.capex_initial.value
    previous_mrr_end = subscribers_start * inputs.price_per_unit.value
    fixed_opex = (
        inputs.opex_salaries.value
        + inputs.opex_rent_utilities.value
        + inputs.opex_software_tools.value
        + inputs.opex_marketing.value
        + inputs.opex_other.value
    )

    for month in range(1, projection_months + 1):
        new_paid = (
            inputs.opex_marketing.value / inputs.cac.value
            if inputs.cac is not None and inputs.cac.value > 0
            else 0.0
        )
        new_organic = subscribers_start * inputs.growth_rate_monthly.value
        churned = subscribers_start * inputs.churn_rate_monthly.value
        net_adds = new_paid + new_organic - churned
        subscribers_end = max(0.0, subscribers_start + net_adds)
        average_subscribers = (subscribers_start + subscribers_end) / 2.0

        mrr_end = subscribers_end * inputs.price_per_unit.value
        # TODO: V1 recognizes subscription revenue in the same month as cash collection.
        # Add annual prepaid/discount/deferred-revenue handling in a later version.
        recognized_revenue = average_subscribers * inputs.price_per_unit.value
        variable_cost = average_subscribers * inputs.variable_cost_per_unit.value
        taxable_profit = recognized_revenue - variable_cost - fixed_opex
        tax = (
            max(0.0, taxable_profit) * inputs.effective_tax_rate.value
            if inputs.effective_tax_rate is not None
            else 0.0
        )
        total_cost = variable_cost + fixed_opex + tax
        net_cash_flow = recognized_revenue - total_cost
        cash_balance += net_cash_flow
        burn_multiple = _burn_multiple(
            net_cash_flow=net_cash_flow,
            mrr_end=mrr_end,
            previous_mrr_end=previous_mrr_end,
        )

        rows.append(
            SubscriptionRecurringMonthlyRow(
                month=month,
                subscribers_start=subscribers_start,
                new_paid=new_paid,
                new_organic=new_organic,
                churned=churned,
                net_adds=net_adds,
                subscribers_end=subscribers_end,
                mrr_end=mrr_end,
                recognized_revenue=recognized_revenue,
                variable_cost=variable_cost,
                fixed_opex=fixed_opex,
                total_cost=total_cost,
                tax=tax,
                net_cash_flow=net_cash_flow,
                cash_balance=cash_balance,
                burn_multiple=burn_multiple,
            )
        )
        subscribers_start = subscribers_end
        previous_mrr_end = mrr_end

    return rows


def _build_summary(
    inputs: _Inputs,
    rows: list[SubscriptionRecurringMonthlyRow],
) -> SubscriptionRecurringSummary:
    last_row = rows[-1]
    gross_margin_per_subscriber = inputs.price_per_unit.value - inputs.variable_cost_per_unit.value
    gross_margin_pct = (
        gross_margin_per_subscriber / inputs.price_per_unit.value
        if inputs.price_per_unit.value > 0
        else None
    )
    summary_confidence = combine_confidences(
        input_value.parameter.confidence for input_value in inputs.used_parameters
    )

    summary = SubscriptionRecurringSummary(
        ending_subscribers=_calculated_parameter(
            last_row.subscribers_end,
            unit="subscribers",
            confidence=summary_confidence,
        ),
        ending_mrr=_calculated_parameter(
            last_row.mrr_end,
            unit="money/month",
            currency=inputs.currency,
            confidence=summary_confidence,
        ),
        ending_cash=_calculated_parameter(
            last_row.cash_balance,
            unit="money",
            currency=inputs.currency,
            confidence=summary_confidence,
        ),
        gross_margin_per_subscriber=_calculated_parameter(
            gross_margin_per_subscriber,
            unit="money/subscriber",
            currency=inputs.currency,
            confidence=summary_confidence,
        ),
        break_even_month=_calculated_parameter(
            _break_even_month(rows),
            unit="month",
            confidence=summary_confidence,
        ),
        payback_period_months=_calculated_parameter(
            _payback_period_months(
                rows,
                initial_cash_after_capex=inputs.founding_capital.value - inputs.capex_initial.value,
            ),
            unit="month",
            confidence=summary_confidence,
        ),
        runway_months=_calculated_parameter(
            _runway_months(rows),
            unit="month",
            confidence=summary_confidence,
        ),
        median_burn_multiple=_calculated_parameter(
            _median(row.burn_multiple for row in rows),
            unit="ratio",
            confidence=summary_confidence,
        ),
    )

    if gross_margin_pct is None:
        summary.gross_margin_pct = _unavailable_parameter("price_per_unit is zero.")
    else:
        summary.gross_margin_pct = _calculated_parameter(
            gross_margin_pct,
            unit="fraction",
            confidence=summary_confidence,
        )

    if gross_margin_per_subscriber <= 0:
        summary.ltv = _unavailable_parameter("gross margin per subscriber is not positive.")
        summary.ltv_to_cac_ratio = _unavailable_parameter(
            "gross margin per subscriber is not positive."
        )
        summary.cac_payback_months = _unavailable_parameter(
            "gross margin per subscriber is not positive."
        )
    elif inputs.churn_rate_monthly.value == 0:
        summary.ltv = _unavailable_parameter("monthly churn is zero.")
    else:
        summary.ltv = _calculated_parameter(
            gross_margin_per_subscriber / inputs.churn_rate_monthly.value,
            unit="money/subscriber",
            currency=inputs.currency,
            confidence=summary_confidence,
        )

    if inputs.cac is None:
        summary.ltv_to_cac_ratio = _not_applicable_parameter("No paid acquisition CAC was used.")
        summary.cac_payback_months = _not_applicable_parameter("No paid acquisition CAC was used.")
    elif gross_margin_per_subscriber > 0:
        if summary.ltv.value is not None and inputs.cac.value > 0:
            summary.ltv_to_cac_ratio = _calculated_parameter(
                summary.ltv.value / inputs.cac.value,
                unit="ratio",
                confidence=summary_confidence,
            )
        summary.cac_payback_months = _calculated_parameter(
            inputs.cac.value / gross_margin_per_subscriber,
            unit="month",
            confidence=summary_confidence,
        )

    return summary


def _calculated_parameter(
    value: T | None,
    *,
    unit: str,
    confidence: float | None,
    currency: str | None = None,
) -> Parameter[T]:
    if value is None:
        return Parameter[T](unit=unit, currency=currency, status=ParameterStatus.UNAVAILABLE)
    return Parameter[T](
        value=value,
        unit=unit,
        currency=currency,
        source=SourceType.CALCULATED,
        confidence=confidence,
        status=ParameterStatus.CALCULATED,
    )


def _unavailable_parameter(notes: str) -> Parameter[float]:
    return Parameter[float](status=ParameterStatus.UNAVAILABLE, notes=notes)


def _not_applicable_parameter(notes: str) -> Parameter[float]:
    return Parameter[float](status=ParameterStatus.NOT_APPLICABLE, notes=notes)


def _break_even_month(rows: list[SubscriptionRecurringMonthlyRow]) -> int | None:
    for row in rows:
        if row.net_cash_flow > 0:
            return row.month
    return None


def _payback_period_months(
    rows: list[SubscriptionRecurringMonthlyRow],
    *,
    initial_cash_after_capex: float,
) -> float | None:
    previous_month = 0
    previous_cash = initial_cash_after_capex
    for row in rows:
        if row.cash_balance >= initial_cash_after_capex:
            if row.cash_balance == previous_cash:
                return float(row.month)
            month_fraction = (initial_cash_after_capex - previous_cash) / (
                row.cash_balance - previous_cash
            )
            return previous_month + month_fraction
        previous_month = row.month
        previous_cash = row.cash_balance
    return None


def _runway_months(rows: list[SubscriptionRecurringMonthlyRow]) -> float | None:
    previous_month = 0
    previous_cash = rows[0].cash_balance - rows[0].net_cash_flow
    for row in rows:
        if row.cash_balance < 0:
            if row.cash_balance == previous_cash:
                return float(row.month)
            month_fraction = (0.0 - previous_cash) / (row.cash_balance - previous_cash)
            return previous_month + month_fraction
        previous_month = row.month
        previous_cash = row.cash_balance
    return None


def _burn_multiple(
    *,
    net_cash_flow: float,
    mrr_end: float,
    previous_mrr_end: float,
) -> float | None:
    net_burn = max(0.0, -net_cash_flow)
    net_new_arr = (mrr_end - previous_mrr_end) * 12.0
    if net_new_arr <= 0:
        return None
    return net_burn / net_new_arr


def _median(values: Any) -> float | None:
    sorted_values = sorted(value for value in values if value is not None)
    if not sorted_values:
        return None
    midpoint = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[midpoint]
    return (sorted_values[midpoint - 1] + sorted_values[midpoint]) / 2.0


def _inputs_used(values: list[_InputValue]) -> list[SubscriptionRecurringInputUsed]:
    return [
        SubscriptionRecurringInputUsed(
            path=input_value.path,
            value=input_value.value,
            unit=input_value.parameter.unit,
            currency=input_value.parameter.currency,
            source=input_value.parameter.source.value if input_value.parameter.source else None,
            source_ref=input_value.parameter.source_ref,
            confidence=input_value.parameter.confidence,
            status=input_value.parameter.status.value,
            has_components=bool(input_value.parameter.components),
            range_source=None,
        )
        for input_value in values
    ]


def _blocked_result(
    *,
    document: BusinessDocument,
    projection_months: int,
    monte_carlo_runs: int,
    random_seed: int,
    errors: list[str],
    warnings: list[str],
    started_at: float,
) -> SubscriptionRecurringComputed:
    return SubscriptionRecurringComputed(
        status=CalculatorRunStatus.BLOCKED,
        calculation_context=CalculationContext(
            calculator_version=CALCULATOR_VERSION,
            input_revision=document.input_revision,
            projection_months=projection_months,
            monte_carlo_runs=monte_carlo_runs,
            random_seed=random_seed,
            warnings=warnings,
        ),
        warnings=warnings,
        errors=errors,
        timing=SubscriptionRecurringTiming(total_elapsed_ms=_elapsed_ms(started_at)),
    )


def _apply_computed(
    document: BusinessDocument,
    computed: SubscriptionRecurringComputed,
) -> BusinessDocument:
    changes = [
        FieldPatch(
            path="computed.subscription_recurring",
            payload=computed.model_dump(mode="python"),
        )
    ]
    if computed.status == CalculatorRunStatus.SUCCESS:
        changes.extend(_compatibility_patches(computed))

    result = apply_schema_patch(
        document,
        BusinessSchemaPatch(actor=SchemaActor.CALCULATOR, changes=changes),
    )
    if not result.accepted:
        raise ValueError(result.rejected_reason)
    return result.new_document


def _compatibility_patches(computed: SubscriptionRecurringComputed) -> list[FieldPatch]:
    summary = computed.summary
    return [
        FieldPatch(
            path="computed.monthly_revenue_projection",
            payload=[row.recognized_revenue for row in computed.monthly_rows],
        ),
        FieldPatch(
            path="computed.monthly_costs_projection",
            payload=[row.total_cost for row in computed.monthly_rows],
        ),
        FieldPatch(
            path="computed.monthly_net_cash_projection",
            payload=[row.cash_balance for row in computed.monthly_rows],
        ),
        FieldPatch(path="computed.break_even_month", payload=summary.break_even_month.value),
        FieldPatch(path="computed.runway_months", payload=summary.runway_months.value),
        FieldPatch(path="computed.ltv", payload=summary.ltv.value),
        FieldPatch(path="computed.ltv_to_cac_ratio", payload=summary.ltv_to_cac_ratio.value),
        FieldPatch(
            path="computed.payback_period_months",
            payload=summary.payback_period_months.value,
        ),
    ]


def _elapsed_ms(started_at: float) -> float:
    return (perf_counter() - started_at) * 1000.0


__all__ = ["calculate_subscription_recurring"]
