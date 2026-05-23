"""Simple Subscription V1 calculator for subscription-recurring businesses.

Implements the cash-survival-first monthly-equivalent model described in
SIMPLE_SUBSCRIPTION_V1.md. Key constraints:
- Single revenue stream only (blocks if multiple streams present).
- Flat organic adds (not percentage growth rate).
- launch_horizon_months pre-revenue months before first operating month.
- Paid acquisition via marketing_spend / CAC.
- New survival metrics: minimum_capital_required, funding_gap_to_break_even,
  target_buffer_capital, cash_out_month.
- Tornado ranked by minimum_capital_required impact; CAC varied, marketing fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random
from time import perf_counter
from typing import Any, TypeVar

from venturescope.contracts import (
    BusinessDocument,
    BusinessSchemaPatch,
    CalculationContext,
    CalculatorRunStatus,
    ConfidenceLabel,
    FieldPatch,
    MonteCarloMetricSummary,
    Parameter,
    ParameterStatus,
    SchemaActor,
    SourceType,
    SubscriptionRecurringComputed,
    SubscriptionRecurringInputUsed,
    SubscriptionRecurringMonteCarloSummary,
    SubscriptionRecurringMonthlyRow,
    SubscriptionRecurringSummary,
    SubscriptionRecurringTiming,
    SubscriptionRecurringTornadoRow,
    apply_schema_patch,
    build_uncertainty_range,
    combine_confidences,
)
from venturescope.contracts.uncertainty import UncertaintyRange

CALCULATOR_VERSION = "subscription_recurring:simple_v1"
MAX_PROJECTION_MONTHS = 60
CHURN_RETENTION_TOLERANCE = 1e-6

_LTV_TO_CAC_CRITICAL_THRESHOLD = 3.0
_GROSS_MARGIN_MIN_PCT = 0.20
_CHURN_MONTHLY_MAX = 0.15
_CAC_PAYBACK_MAX_MONTHS = 24.0
_TARGET_BUFFER_MONTHS = 3

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class _InputValue:
    path: str
    parameter: Parameter[Any]
    value: float


@dataclass(frozen=True, slots=True)
class _Inputs:
    currency: str
    # V1 normalized names
    price_per_unit: _InputValue  # monthly_arpu
    subscribers_initial: _InputValue  # active_subscribers_initial
    variable_cost_per_unit: _InputValue  # variable_cost_per_subscriber_month
    churn_rate_monthly: _InputValue  # monthly_logo_churn_rate
    organic_new_subscribers: _InputValue | None  # organic_new_subscribers_per_month (flat)
    cac: _InputValue | None  # cac_per_paid_subscriber
    opex_salaries: _InputValue
    opex_rent_utilities: _InputValue
    opex_marketing: _InputValue  # monthly_marketing_spend
    opex_other: _InputValue
    fixed_serving_cost: _InputValue | None
    founding_capital: _InputValue  # starting_capital
    capex_initial: _InputValue
    launch_horizon_months: int
    effective_tax_rate: _InputValue | None
    target_runway_months: _InputValue | None
    used_parameters: list[_InputValue]


@dataclass(frozen=True, slots=True)
class _MetricSnapshot:
    ending_cash: float | None
    runway_months: float | None
    break_even_month: float | None
    cash_out_month: float | None
    minimum_capital_required: float | None
    ltv_to_cac_ratio: float | None


def calculate_subscription_recurring(
    document: BusinessDocument,
    *,
    projection_months: int,
    monte_carlo_runs: int,
    random_seed: int,
) -> BusinessDocument:
    started_at = perf_counter()
    errors: list[str] = []
    warnings: list[str] = []

    _validate_runtime_settings(
        projection_months=projection_months,
        monte_carlo_runs=monte_carlo_runs,
        random_seed=random_seed,
        errors=errors,
    )

    inputs = _collect_inputs(
        document,
        projection_months=projection_months,
        errors=errors,
        warnings=warnings,
    )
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

    _add_structural_warnings(inputs, warnings)

    base_started_at = perf_counter()
    rows = _build_monthly_rows(inputs, projection_months)
    base_elapsed_ms = _elapsed_ms(base_started_at)
    summary = _build_summary(inputs, rows)
    _add_sanity_warnings(summary, inputs, warnings)

    tornado_started_at = perf_counter()
    tornado = _build_tornado(inputs, projection_months, summary)
    tornado_elapsed_ms = _elapsed_ms(tornado_started_at)

    monte_carlo_started_at = perf_counter()
    monte_carlo = _build_monte_carlo(
        inputs,
        projection_months=projection_months,
        monte_carlo_runs=monte_carlo_runs,
        random_seed=random_seed,
    )
    monte_carlo_elapsed_ms = _elapsed_ms(monte_carlo_started_at)

    if monte_carlo is not None and monte_carlo.probability_cashout_within_projection is not None:
        if monte_carlo.probability_cashout_within_projection > 0.5:
            warnings.append(
                f"High cash-out risk: "
                f"{monte_carlo.probability_cashout_within_projection:.0%} of simulations "
                "ran out of cash within the projection horizon."
            )

    computed = SubscriptionRecurringComputed(
        status=CalculatorRunStatus.SUCCESS,
        calculation_context=CalculationContext(
            calculator_version=CALCULATOR_VERSION,
            input_revision=document.input_revision,
            projection_months=projection_months,
            monte_carlo_runs=monte_carlo_runs,
            random_seed=random_seed,
            fx_rate_refs=[],
            warnings=warnings,
        ),
        inputs_used=_inputs_used(inputs.used_parameters),
        summary=summary,
        monthly_rows=rows,
        tornado=tornado,
        monte_carlo=monte_carlo,
        warnings=warnings,
        timing=SubscriptionRecurringTiming(
            base_case_elapsed_ms=base_elapsed_ms,
            tornado_elapsed_ms=tornado_elapsed_ms,
            monte_carlo_elapsed_ms=monte_carlo_elapsed_ms,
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
    projection_months: int,
    errors: list[str],
    warnings: list[str],
) -> _Inputs | None:
    # V1 blocks if multiple revenue streams are present.
    if len(document.revenue_streams) > 1:
        errors.append(
            "Simple Subscription V1 requires a single revenue stream. "
            "Multiple revenue streams are present; select a primary stream "
            "or reduce to one stream."
        )
        return None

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
            requires_components=True,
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
    opex_salaries = required[3]
    opex_rent_utilities = required[4]
    opex_marketing = required[5]
    opex_other = required[6]
    founding_capital = required[7]
    capex_initial = required[8]

    assert price_per_unit is not None
    assert subscribers_initial is not None
    assert variable_cost_per_unit is not None
    assert opex_salaries is not None
    assert opex_rent_utilities is not None
    assert opex_marketing is not None
    assert opex_other is not None
    assert founding_capital is not None
    assert capex_initial is not None

    fixed_serving_cost = _optional_float(
        "core.fixed_serving_cost_monthly",
        document.core.fixed_serving_cost_monthly,
        errors=errors,
        is_money=True,
    )

    _validate_positive(price_per_unit, errors)
    _validate_non_negative(subscribers_initial, errors)
    _validate_non_negative(variable_cost_per_unit, errors)
    _validate_non_negative(opex_salaries, errors)
    _validate_non_negative(opex_rent_utilities, errors)
    _validate_non_negative(opex_marketing, errors)
    _validate_non_negative(opex_other, errors)
    _validate_non_negative(founding_capital, errors)
    _validate_non_negative(capex_initial, errors)
    if fixed_serving_cost is not None:
        _validate_non_negative(fixed_serving_cost, errors)

    churn_rate_monthly = _resolve_churn(customer_dynamics, errors=errors)
    if churn_rate_monthly is not None:
        _validate_percent(churn_rate_monthly, errors)
        churn_rate_monthly = _percent_to_fraction(churn_rate_monthly)

    # Organic flat adds per month (optional; 0 = pure paid acquisition).
    organic_new_subscribers = _optional_float(
        "revenue_streams[0].organic_new_subscribers_per_month",
        stream.organic_new_subscribers_per_month,
        errors=errors,
    )
    if organic_new_subscribers is not None:
        _validate_non_negative(organic_new_subscribers, errors)

    # Paid acquisition: CAC required when marketing_spend > 0.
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
        _validate_percent(effective_tax_rate, errors)
        effective_tax_rate = _percent_to_fraction(effective_tax_rate)

    target_runway_months = _optional_float(
        "core.target_runway_months",
        document.core.target_runway_months,
        errors=errors,
    )
    if target_runway_months is not None:
        _validate_non_negative(target_runway_months, errors)
        if target_runway_months.value > projection_months:
            errors.append("core.target_runway_months cannot exceed projection_months.")

    # launch_horizon_months: defaults to 0 if not set.
    lh_value = document.core.launch_horizon_months.value
    if lh_value is None:
        launch_horizon_months = 0
    elif int(lh_value) < 0:
        errors.append("core.launch_horizon_months must be non-negative.")
        return None
    else:
        launch_horizon_months = int(lh_value)

    currency = _single_currency(
        [
            price_per_unit,
            variable_cost_per_unit,
            opex_salaries,
            opex_rent_utilities,
            opex_marketing,
            opex_other,
            founding_capital,
            capex_initial,
            cac,
            fixed_serving_cost,
        ],
        errors=errors,
    )

    if errors or churn_rate_monthly is None or currency is None:
        return None

    # ``units_per_month_initial`` is documented as "subscribers at the first operating
    # revenue month". With ``launch_horizon_months > 0`` the simulator already treats it
    # as the at-launch count (see _simulate_path: subscribers_start = subscribers_initial
    # is set on the first post-pre-launch month). Previously this combination was blocked
    # as "ambiguous", but that produced an unresolvable planner loop: the planner could
    # not communicate "the user means at-launch, not today" back to the validator. The
    # planner question explicitly asks for the at-launch count, so we trust the value.

    used_parameters: list[_InputValue] = [
        price_per_unit,
        subscribers_initial,
        variable_cost_per_unit,
        churn_rate_monthly,
        opex_salaries,
        opex_rent_utilities,
        opex_marketing,
        opex_other,
        founding_capital,
        capex_initial,
    ]
    if fixed_serving_cost is not None:
        used_parameters.append(fixed_serving_cost)
    if organic_new_subscribers is not None:
        used_parameters.append(organic_new_subscribers)
    if cac is not None:
        used_parameters.append(cac)
    if effective_tax_rate is not None:
        used_parameters.append(effective_tax_rate)
    if target_runway_months is not None:
        used_parameters.append(target_runway_months)

    return _Inputs(
        currency=currency,
        price_per_unit=price_per_unit,
        subscribers_initial=subscribers_initial,
        variable_cost_per_unit=variable_cost_per_unit,
        churn_rate_monthly=churn_rate_monthly,
        organic_new_subscribers=organic_new_subscribers,
        cac=cac,
        opex_salaries=opex_salaries,
        opex_rent_utilities=opex_rent_utilities,
        opex_marketing=opex_marketing,
        opex_other=opex_other,
        fixed_serving_cost=fixed_serving_cost,
        founding_capital=founding_capital,
        capex_initial=capex_initial,
        launch_horizon_months=launch_horizon_months,
        effective_tax_rate=effective_tax_rate,
        target_runway_months=target_runway_months,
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
        if requires_components:
            errors.append(f"{path} requires components but has no value yet.")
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
    # ADR-0005 §E: requires-components paths must carry ≥1 component regardless
    # of source. Previously WEB/DOCUMENT bypassed this check with only a
    # warning; that allowed sub-component web results to masquerade as
    # aggregate totals (e.g. one equipment price filling the whole capex_initial).
    if (
        requires_components
        and numeric_value is not None
        and numeric_value > 0
        and not parameter.components
    ):
        errors.append(f"{path} is an unexplained aggregate and requires components.")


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
    churn_value = _optional_float(
        "customer_dynamics.monthly_churn_rate",
        customer_dynamics.monthly_churn_rate,
        errors=errors,
    )
    if churn_value is None:
        errors.append("customer_dynamics.monthly_churn_rate is required.")
        return None
    return churn_value


def _validate_positive(input_value: _InputValue, errors: list[str]) -> None:
    if input_value.value <= 0:
        errors.append(f"{input_value.path} must be greater than zero.")


def _validate_non_negative(input_value: _InputValue, errors: list[str]) -> None:
    if input_value.value < 0:
        errors.append(f"{input_value.path} must be non-negative.")


def _validate_fraction(input_value: _InputValue, errors: list[str]) -> None:
    if not 0.0 <= input_value.value <= 1.0:
        errors.append(f"{input_value.path} must be between 0 and 1.")


def _validate_percent(input_value: _InputValue, errors: list[str]) -> None:
    if not 0.0 <= input_value.value <= 100.0:
        errors.append(f"{input_value.path} must be between 0 and 100 (percent).")


def _percent_to_fraction(input_value: _InputValue) -> _InputValue:
    """Convert a percent input (0-100) to its decimal-fraction equivalent (0-1).

    Search and user input for rates (churn, tax) almost always arrive as
    percentages — web sources quote ``5%`` not ``0.05``. The schema stores
    them as percent (0-100) so the planner doesn't have to pre-convert and
    can't silently lose a factor of 100. Internal calculator math uses the
    fraction throughout; this helper converts at the input boundary so the
    rest of the engine stays untouched.
    """
    return replace(input_value, value=input_value.value / 100.0)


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
    opening_cash = inputs.founding_capital.value - inputs.capex_initial.value
    cash_balance = opening_cash
    fixed_opex = (
        inputs.opex_salaries.value
        + inputs.opex_rent_utilities.value
        + inputs.opex_marketing.value
        + inputs.opex_other.value
        + (inputs.fixed_serving_cost.value if inputs.fixed_serving_cost is not None else 0.0)
    )
    previous_mrr_end = 0.0
    operating_started = False
    current_op_subscribers = 0.0

    for month in range(1, projection_months + 1):
        is_pre_launch = month <= inputs.launch_horizon_months

        if is_pre_launch:
            net_cash_flow = -fixed_opex
            cash_balance += net_cash_flow
            rows.append(
                SubscriptionRecurringMonthlyRow(
                    month=month,
                    subscribers_start=0.0,
                    new_paid=0.0,
                    new_organic=0.0,
                    churned=0.0,
                    net_adds=0.0,
                    subscribers_end=0.0,
                    mrr_end=0.0,
                    recognized_revenue=0.0,
                    variable_cost=0.0,
                    fixed_opex=fixed_opex,
                    total_cost=fixed_opex,
                    tax=0.0,
                    net_cash_flow=net_cash_flow,
                    cash_balance=cash_balance,
                    burn_multiple=None,
                )
            )
        else:
            if not operating_started:
                subscribers_start = inputs.subscribers_initial.value
                operating_started = True
            else:
                subscribers_start = current_op_subscribers

            new_paid = (
                inputs.opex_marketing.value / inputs.cac.value
                if inputs.cac is not None and inputs.cac.value > 0
                else 0.0
            )
            new_organic = (
                inputs.organic_new_subscribers.value
                if inputs.organic_new_subscribers is not None
                else 0.0
            )
            churned = subscribers_start * inputs.churn_rate_monthly.value
            net_adds = new_paid + new_organic - churned
            subscribers_end = max(0.0, subscribers_start + net_adds)
            average_subscribers = (subscribers_start + subscribers_end) / 2.0

            mrr_end = subscribers_end * inputs.price_per_unit.value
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
            current_op_subscribers = subscribers_end
            previous_mrr_end = mrr_end

    return rows


def _build_summary(
    inputs: _Inputs,
    rows: list[SubscriptionRecurringMonthlyRow],
) -> SubscriptionRecurringSummary:
    last_row = rows[-1]
    opening_cash = inputs.founding_capital.value - inputs.capex_initial.value
    fixed_opex_monthly = (
        inputs.opex_salaries.value
        + inputs.opex_rent_utilities.value
        + inputs.opex_marketing.value
        + inputs.opex_other.value
        + (inputs.fixed_serving_cost.value if inputs.fixed_serving_cost is not None else 0.0)
    )
    gross_margin_per_subscriber = inputs.price_per_unit.value - inputs.variable_cost_per_unit.value
    gross_margin_pct = (
        gross_margin_per_subscriber / inputs.price_per_unit.value
        if inputs.price_per_unit.value > 0
        else None
    )
    summary_confidence = combine_confidences(
        input_value.parameter.confidence for input_value in inputs.used_parameters
    )

    # Survival metrics.
    min_projected_cash = min(row.cash_balance for row in rows)
    if min_projected_cash < 0:
        min_cap_required = inputs.founding_capital.value + abs(min_projected_cash)
    else:
        min_cap_required = inputs.founding_capital.value

    target_buffer = min_cap_required + _TARGET_BUFFER_MONTHS * fixed_opex_monthly

    be_month = _break_even_month(rows)
    if be_month is not None:
        cash_through_be = [opening_cash] + [
            row.cash_balance for row in rows if row.month <= be_month
        ]
        min_cash_through_be = min(cash_through_be)
        funding_gap = max(0.0, -min_cash_through_be)
    else:
        funding_gap = None

    cash_out_m = next((row.month for row in rows if row.cash_balance < 0), None)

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
            be_month,
            unit="month",
            confidence=summary_confidence,
        ),
        cash_out_month=_cash_out_month_parameter(cash_out_m, summary_confidence),
        payback_period_months=_calculated_parameter(
            _payback_period_months(rows, initial_cash=opening_cash),
            unit="month",
            confidence=summary_confidence,
        ),
        runway_months=_runway_months_parameter(_runway_months(rows), summary_confidence),
        minimum_capital_required=_calculated_parameter(
            min_cap_required,
            unit="money",
            currency=inputs.currency,
            confidence=summary_confidence,
        ),
        funding_gap_to_break_even=(
            _calculated_parameter(
                funding_gap,
                unit="money",
                currency=inputs.currency,
                confidence=summary_confidence,
            )
            if funding_gap is not None
            else _unavailable_parameter(
                "Operating break-even not reached within projection horizon."
            )
        ),
        target_buffer_capital=_calculated_parameter(
            target_buffer,
            unit="money",
            currency=inputs.currency,
            confidence=summary_confidence,
        ),
        median_burn_multiple=_calculated_parameter(
            _median(row.burn_multiple for row in rows),
            unit="ratio",
            confidence=summary_confidence,
        ),
    )

    churn = inputs.churn_rate_monthly.value
    summary.monthly_retention_rate = _calculated_parameter(
        1.0 - churn,
        unit="fraction",
        confidence=summary_confidence,
    )
    summary.avg_customer_lifetime_months = (
        _calculated_parameter(1.0 / churn, unit="month", confidence=summary_confidence)
        if churn > 0
        else _unavailable_parameter("monthly churn is zero.")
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


def _add_structural_warnings(inputs: _Inputs, warnings: list[str]) -> None:
    """V1 model-limitation warnings required by the spec."""
    warnings.append(
        "OPEX is modeled as flat monthly spend; hiring ramps and step costs are not modeled."
    )
    warnings.append(
        "Cohort retention not modeled; blended monthly churn rate applied to all subscribers."
    )
    warnings.append(
        "Annual/prepaid billing not modeled; all subscription revenue recognized monthly."
    )
    if inputs.cac is not None and inputs.cac.value > 0:
        warnings.append(
            "CAC modeled as constant over projection horizon; channel saturation not modeled."
        )
    if inputs.capex_initial.value > 0:
        warnings.append("CAPEX modeled as upfront payment in month 0; CAPEX schedule not modeled.")
    if inputs.effective_tax_rate is not None:
        warnings.append("Tax timing simplified; actual tax timing may vary.")


def _add_sanity_warnings(
    summary: SubscriptionRecurringSummary,
    inputs: _Inputs,
    warnings: list[str],
) -> None:
    gm = summary.gross_margin_pct.value
    if gm is not None and gm < _GROSS_MARGIN_MIN_PCT:
        warnings.append(
            f"Gross margin is {gm:.1%}, below the {_GROSS_MARGIN_MIN_PCT:.0%} sanity threshold "
            "for subscription businesses."
        )

    if inputs.churn_rate_monthly.value > _CHURN_MONTHLY_MAX:
        warnings.append(
            f"Monthly churn rate {inputs.churn_rate_monthly.value:.1%} exceeds "
            f"the {_CHURN_MONTHLY_MAX:.0%} sanity threshold."
        )

    # Critical flag: LTV:CAC < 3 (V1 threshold per spec).
    ltv_cac = summary.ltv_to_cac_ratio.value
    if ltv_cac is not None and ltv_cac < _LTV_TO_CAC_CRITICAL_THRESHOLD:
        warnings.append(
            f"LTV:CAC ratio {ltv_cac:.2f} is below the {_LTV_TO_CAC_CRITICAL_THRESHOLD:.0f}:1 "
            "recommended threshold for sustainable subscription growth."
        )

    # Critical flag: CAC payback > subscriber lifetime.
    payback = summary.cac_payback_months.value
    if payback is not None and inputs.cac is not None and inputs.churn_rate_monthly.value > 0:
        lifetime = 1.0 / inputs.churn_rate_monthly.value
        if payback > lifetime:
            warnings.append(
                f"CAC payback ({payback:.1f} months) exceeds subscriber lifetime "
                f"({lifetime:.1f} months). CAC cannot be recovered before subscriber churns."
            )
    elif payback is not None and payback > _CAC_PAYBACK_MAX_MONTHS:
        warnings.append(
            f"CAC payback {payback:.1f} months exceeds "
            f"the {_CAC_PAYBACK_MAX_MONTHS:.0f}-month sanity threshold."
        )

    # Critical flag: cash-out before break-even.
    cash_out = summary.cash_out_month.value
    break_even = summary.break_even_month.value
    if cash_out is not None and break_even is not None and cash_out < break_even:
        warnings.append(
            f"Operating break-even is month {break_even}, "
            f"but projected cash-out is month {cash_out}."
        )
    elif break_even is None and cash_out is not None:
        warnings.append(
            f"Operating break-even not reached before projected cash-out in month {cash_out}."
        )

    # Critical flag: minimum capital required exceeds starting capital.
    min_cap = summary.minimum_capital_required.value
    if min_cap is not None and min_cap > inputs.founding_capital.value:
        warnings.append(
            f"Minimum capital required ({min_cap:,.0f} {inputs.currency}) exceeds "
            f"current starting capital ({inputs.founding_capital.value:,.0f} {inputs.currency}). "
            "Additional funding needed to avoid cash-out."
        )

    if summary.break_even_month.status == ParameterStatus.UNAVAILABLE:
        warnings.append("Operating break-even was not reached within the projection horizon.")

    if summary.runway_months.status == ParameterStatus.UNAVAILABLE:
        warnings.append("Cash does not run out within the projection horizon.")


def _build_tornado(
    inputs: _Inputs,
    projection_months: int,
    base_summary: SubscriptionRecurringSummary,
) -> list[SubscriptionRecurringTornadoRow]:
    base_snapshot = _metric_snapshot(base_summary)
    rows: list[SubscriptionRecurringTornadoRow] = []

    for input_value in _analysis_inputs(inputs):
        uncertainty_range = _uncertainty_range_for(input_value)
        if uncertainty_range is None:
            continue

        low_inputs = _override_input(inputs, input_value.path, uncertainty_range.low)
        high_inputs = _override_input(inputs, input_value.path, uncertainty_range.high)
        low_summary = _build_summary(
            low_inputs,
            _build_monthly_rows(low_inputs, projection_months),
        )
        high_summary = _build_summary(
            high_inputs,
            _build_monthly_rows(high_inputs, projection_months),
        )
        low_snapshot = _metric_snapshot(low_summary)
        high_snapshot = _metric_snapshot(high_summary)

        rows.extend(
            _tornado_rows_for_input(
                input_value=input_value,
                uncertainty_range=uncertainty_range,
                base=base_snapshot,
                low=low_snapshot,
                high=high_snapshot,
            )
        )

    # Sort by minimum_capital_required delta first (primary ranking metric per spec),
    # then by delta_abs for all other metrics.
    def sort_key(row: SubscriptionRecurringTornadoRow) -> tuple[int, float]:
        is_primary = 1 if row.metric_name == "minimum_capital_required" else 0
        delta = row.delta_abs if row.delta_abs is not None else -1.0
        return (is_primary, delta)

    return sorted(rows, key=sort_key, reverse=True)


def _tornado_rows_for_input(
    *,
    input_value: _InputValue,
    uncertainty_range: UncertaintyRange,
    base: _MetricSnapshot,
    low: _MetricSnapshot,
    high: _MetricSnapshot,
) -> list[SubscriptionRecurringTornadoRow]:
    return [
        _tornado_row(
            input_value=input_value,
            uncertainty_range=uncertainty_range,
            metric_name="minimum_capital_required",
            base_value=base.minimum_capital_required,
            low_metric_value=low.minimum_capital_required,
            high_metric_value=high.minimum_capital_required,
        ),
        _tornado_row(
            input_value=input_value,
            uncertainty_range=uncertainty_range,
            metric_name="ending_cash",
            base_value=base.ending_cash,
            low_metric_value=low.ending_cash,
            high_metric_value=high.ending_cash,
        ),
        _tornado_row(
            input_value=input_value,
            uncertainty_range=uncertainty_range,
            metric_name="runway_months",
            base_value=base.runway_months,
            low_metric_value=low.runway_months,
            high_metric_value=high.runway_months,
        ),
        _tornado_row(
            input_value=input_value,
            uncertainty_range=uncertainty_range,
            metric_name="break_even_month",
            base_value=base.break_even_month,
            low_metric_value=low.break_even_month,
            high_metric_value=high.break_even_month,
        ),
    ]


def _tornado_row(
    *,
    input_value: _InputValue,
    uncertainty_range: UncertaintyRange,
    metric_name: str,
    base_value: float | None,
    low_metric_value: float | None,
    high_metric_value: float | None,
) -> SubscriptionRecurringTornadoRow:
    return SubscriptionRecurringTornadoRow(
        input_path=input_value.path,
        metric_name=metric_name,
        base_value=base_value,
        low_input_value=uncertainty_range.low,
        high_input_value=uncertainty_range.high,
        low_metric_value=low_metric_value,
        high_metric_value=high_metric_value,
        delta_abs=_metric_delta(base_value, low_metric_value, high_metric_value),
        range_source=uncertainty_range.source,
    )


def _build_monte_carlo(
    inputs: _Inputs,
    *,
    projection_months: int,
    monte_carlo_runs: int,
    random_seed: int,
) -> SubscriptionRecurringMonteCarloSummary | None:
    if monte_carlo_runs <= 0:
        return None

    ranged_inputs = [
        (input_value, uncertainty_range)
        for input_value in _analysis_inputs(inputs)
        if (uncertainty_range := _uncertainty_range_for(input_value)) is not None
    ]
    random = Random(random_seed)
    ending_cash_values: list[float | None] = []
    runway_values: list[float | None] = []
    break_even_values: list[float | None] = []
    min_cap_values: list[float | None] = []
    ltv_to_cac_values: list[float | None] = []
    cashout_count = 0
    cashout_before_target_count = 0
    break_even_before_cashout_count = 0
    target_runway_months = (
        int(inputs.target_runway_months.value) if inputs.target_runway_months is not None else None
    )

    for _ in range(monte_carlo_runs):
        sampled_inputs = inputs
        for input_value, uncertainty_range in ranged_inputs:
            sampled_inputs = _override_input(
                sampled_inputs,
                input_value.path,
                random.triangular(
                    uncertainty_range.low,
                    uncertainty_range.high,
                    uncertainty_range.base,
                ),
            )

        sampled_rows = _build_monthly_rows(sampled_inputs, projection_months)
        sampled_summary = _build_summary(sampled_inputs, sampled_rows)
        snapshot = _metric_snapshot(sampled_summary)
        ending_cash_values.append(snapshot.ending_cash)
        runway_values.append(snapshot.runway_months)
        break_even_values.append(snapshot.break_even_month)
        min_cap_values.append(snapshot.minimum_capital_required)
        ltv_to_cac_values.append(snapshot.ltv_to_cac_ratio)

        cashout_month = snapshot.runway_months
        break_even = snapshot.break_even_month
        if cashout_month is not None:
            cashout_count += 1
            if target_runway_months is not None and cashout_month < target_runway_months:
                cashout_before_target_count += 1
        if break_even is not None and (cashout_month is None or break_even < cashout_month):
            break_even_before_cashout_count += 1

    mc_warnings: list[str] = []
    if target_runway_months is None:
        mc_warnings.append(
            "Target runway was not provided; probability_cashout_before_target was not calculated."
        )
    if monte_carlo_runs < 1000:
        mc_warnings.append(
            f"Only {monte_carlo_runs} Monte Carlo runs; "
            "p05/p95 tails may be unstable. Use 1000+ for reliable results."
        )

    parameters_varied = [iv.path for iv, _ in ranged_inputs]

    return SubscriptionRecurringMonteCarloSummary(
        runs=monte_carlo_runs,
        random_seed=random_seed,
        probability_cashout_within_projection=cashout_count / monte_carlo_runs,
        probability_cashout_before_target=(
            cashout_before_target_count / monte_carlo_runs
            if target_runway_months is not None
            else None
        ),
        probability_break_even_before_cashout=break_even_before_cashout_count / monte_carlo_runs,
        target_runway_months=target_runway_months,
        parameters_varied=parameters_varied,
        metrics=[
            _monte_carlo_metric("ending_cash", ending_cash_values),
            _monte_carlo_metric("runway_months", runway_values),
            _monte_carlo_metric("break_even_month", break_even_values),
            _monte_carlo_metric("minimum_capital_required", min_cap_values),
            _monte_carlo_metric("ltv_to_cac_ratio", ltv_to_cac_values),
        ],
        warnings=mc_warnings,
    )


def _metric_snapshot(summary: SubscriptionRecurringSummary) -> _MetricSnapshot:
    return _MetricSnapshot(
        ending_cash=summary.ending_cash.value,
        runway_months=summary.runway_months.value,
        break_even_month=(
            float(summary.break_even_month.value)
            if summary.break_even_month.value is not None
            else None
        ),
        cash_out_month=(
            float(summary.cash_out_month.value)
            if summary.cash_out_month.value is not None
            else None
        ),
        minimum_capital_required=summary.minimum_capital_required.value,
        ltv_to_cac_ratio=summary.ltv_to_cac_ratio.value,
    )


def _monte_carlo_metric(
    metric_name: str,
    values: list[float | None],
) -> MonteCarloMetricSummary:
    sorted_values = sorted(value for value in values if value is not None)
    return MonteCarloMetricSummary(
        metric_name=metric_name,
        p05=_percentile(sorted_values, 0.05),
        p50=_percentile(sorted_values, 0.50),
        p95=_percentile(sorted_values, 0.95),
        mean=sum(sorted_values) / len(sorted_values) if sorted_values else None,
    )


def _percentile(sorted_values: list[float], probability: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * probability
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    return (
        sorted_values[lower_index]
        + (sorted_values[upper_index] - sorted_values[lower_index]) * fraction
    )


def _analysis_inputs(inputs: _Inputs) -> list[_InputValue]:
    """Inputs varied in tornado and Monte Carlo.

    Per V1 spec:
    - Always vary: price_per_unit, variable_cost_per_unit, churn, CAC.
    - Optionally vary: opex_* (except marketing), capex, effective_tax_rate.
    - Never vary: founding_capital, opex_marketing (management choices).
    """
    values = [
        inputs.price_per_unit,
        inputs.variable_cost_per_unit,
        inputs.churn_rate_monthly,
        inputs.opex_salaries,
        inputs.opex_rent_utilities,
        inputs.opex_other,
        inputs.capex_initial,
    ]
    if inputs.fixed_serving_cost is not None:
        values.append(inputs.fixed_serving_cost)
    if inputs.cac is not None:
        values.append(inputs.cac)
    if inputs.effective_tax_rate is not None:
        values.append(inputs.effective_tax_rate)
    return values


def _uncertainty_range_for(input_value: _InputValue) -> UncertaintyRange | None:
    lower_bound, upper_bound = _bounds_for_path(input_value.path)
    valid_range = (
        input_value.parameter.valid_range
        if input_value.parameter.value == input_value.value
        else None
    )
    return build_uncertainty_range(
        base=input_value.value,
        confidence=input_value.parameter.confidence,
        valid_range=valid_range,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )


def _bounds_for_path(path: str) -> tuple[float | None, float | None]:
    if path in {
        "customer_dynamics.monthly_churn_rate",
        "core.effective_tax_rate",
    }:
        return 0.0, 1.0
    return 0.0, None


def _override_input(inputs: _Inputs, path: str, value: float) -> _Inputs:
    field_name = _input_field_name(path)
    if field_name is None:
        return inputs

    current = getattr(inputs, field_name)
    if current is None:
        return inputs
    overridden_value = replace(current, value=value)
    used_parameters = [
        overridden_value if input_value.path == path else input_value
        for input_value in inputs.used_parameters
    ]
    return replace(inputs, **{field_name: overridden_value, "used_parameters": used_parameters})


def _input_field_name(path: str) -> str | None:
    return {
        "revenue_streams[0].price_per_unit": "price_per_unit",
        "revenue_streams[0].units_per_month_initial": "subscribers_initial",
        "revenue_streams[0].variable_cost_per_unit": "variable_cost_per_unit",
        "revenue_streams[0].organic_new_subscribers_per_month": "organic_new_subscribers",
        "customer_dynamics.monthly_churn_rate": "churn_rate_monthly",
        "customer_dynamics.acquisition_cost_per_customer": "cac",
        "core.opex_salaries_monthly": "opex_salaries",
        "core.opex_rent_utilities_monthly": "opex_rent_utilities",
        "core.opex_marketing_monthly": "opex_marketing",
        "core.opex_other_monthly": "opex_other",
        "core.fixed_serving_cost_monthly": "fixed_serving_cost",
        "core.founding_capital": "founding_capital",
        "core.capex_initial": "capex_initial",
        "core.effective_tax_rate": "effective_tax_rate",
    }.get(path)


def _metric_delta(
    base_value: float | None,
    low_value: float | None,
    high_value: float | None,
) -> float | None:
    if base_value is None or (low_value is None and high_value is None):
        return None
    candidates = [abs(value - base_value) for value in (low_value, high_value) if value is not None]
    return max(candidates) if candidates else None


def _runway_months_parameter(
    runway: float | None,
    confidence: ConfidenceLabel | None,
) -> Parameter[float]:
    if runway is None:
        return Parameter[float](
            status=ParameterStatus.UNAVAILABLE,
            unit="month",
            notes="Cash does not run out within the projection horizon.",
        )
    return _calculated_parameter(runway, unit="month", confidence=confidence)


def _cash_out_month_parameter(
    cash_out_month: int | None,
    confidence: ConfidenceLabel | None,
) -> Parameter[int]:
    if cash_out_month is None:
        return Parameter[int](
            status=ParameterStatus.UNAVAILABLE,
            unit="month",
            notes="Cash does not run out within the projection horizon.",
        )
    return _calculated_parameter(cash_out_month, unit="month", confidence=confidence)


def _calculated_parameter(
    value: T | None,
    *,
    unit: str,
    confidence: ConfidenceLabel | None,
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
    """First month where monthly operating net cash flow >= 0."""
    for row in rows:
        if row.net_cash_flow >= 0:
            return row.month
    return None


def _payback_period_months(
    rows: list[SubscriptionRecurringMonthlyRow],
    *,
    initial_cash: float,
) -> float | None:
    previous_month = 0
    previous_cash = initial_cash
    for row in rows:
        if row.cash_balance >= initial_cash:
            if row.cash_balance == previous_cash:
                return float(row.month)
            month_fraction = (initial_cash - previous_cash) / (row.cash_balance - previous_cash)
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
    inputs_used: list[SubscriptionRecurringInputUsed] = []
    for input_value in values:
        uncertainty_range = _uncertainty_range_for(input_value)
        inputs_used.append(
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
                range_source=uncertainty_range.source if uncertainty_range is not None else None,
            )
        )
    return inputs_used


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
            payload=computed.model_dump(mode="json"),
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
        FieldPatch(
            path="computed.minimum_capital_required",
            payload=summary.minimum_capital_required.value,
        ),
        FieldPatch(
            path="computed.funding_gap_to_break_even",
            payload=summary.funding_gap_to_break_even.value,
        ),
    ]


def _elapsed_ms(started_at: float) -> float:
    return (perf_counter() - started_at) * 1000.0


__all__ = ["calculate_subscription_recurring"]
