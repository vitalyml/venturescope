from __future__ import annotations

import pytest

from venturescope.calculators import calculate_subscription_recurring
from venturescope.contracts import (
    AtomicParameter,
    BusinessDocument,
    Parameter,
    ParameterComponent,
    ParameterStatus,
    SourceType,
    SubscriptionRecurringComputed,
)


def test_subscription_recurring_base_case_populates_computed_result() -> None:
    document = _document()
    document.input_revision = 5
    document.schema_revision = 5

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    assert result is not document
    assert result.input_revision == 5
    assert result.schema_revision == 6
    assert result.computed is not None
    assert result.computed.subscription_recurring is not None

    computed = result.computed.subscription_recurring
    assert computed.status == "SUCCESS"
    assert computed.calculation_context is not None
    assert computed.calculation_context.input_revision == 5
    assert computed.calculation_context.projection_months == 3
    assert len(computed.monthly_rows) == 3

    first_row = computed.monthly_rows[0]
    assert first_row.subscribers_start == 100.0
    assert first_row.new_paid == 10.0
    assert first_row.new_organic == 10.0
    assert first_row.churned == 5.0
    assert first_row.subscribers_end == 115.0
    assert first_row.recognized_revenue == 5375.0
    assert first_row.total_cost == 4895.0
    assert first_row.net_cash_flow == 480.0
    assert first_row.cash_balance == 10480.0

    assert computed.summary.break_even_month.value == 1
    assert computed.summary.gross_margin_per_subscriber.value == 40.0
    assert computed.summary.gross_margin_pct.value == 0.8
    assert computed.summary.ltv.value == 800.0
    assert computed.summary.ltv_to_cac_ratio.value == 8.0
    assert computed.summary.cac_payback_months.value == 2.5
    assert computed.summary.ending_cash.confidence == 0.8

    assert result.computed.monthly_revenue_projection == [
        row.recognized_revenue for row in computed.monthly_rows
    ]
    assert result.computed.monthly_costs_projection == [
        row.total_cost for row in computed.monthly_rows
    ]
    assert result.computed.monthly_net_cash_projection == [
        row.cash_balance for row in computed.monthly_rows
    ]
    assert result.computed.break_even_month == 1
    assert result.computed.ltv == 800.0


def test_subscription_recurring_blocks_missing_required_input() -> None:
    document = _document()
    document.core.capex_initial = Parameter[float]()

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert "core.capex_initial is required." in computed.errors
    assert result.computed is not None
    assert result.computed.monthly_revenue_projection is None


def test_subscription_recurring_blocks_missing_confidence() -> None:
    document = _document()
    document.revenue_streams[0].price_per_unit.confidence = None

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert "revenue_streams[0].price_per_unit is missing confidence." in computed.errors


def test_subscription_recurring_blocks_default_high_impact_input() -> None:
    document = _document()
    document.core.opex_salaries_monthly.source = SourceType.DEFAULT

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert (
        "core.opex_salaries_monthly uses a default value; explicit planner input is required."
        in computed.errors
    )


def test_subscription_recurring_blocks_unexplained_user_aggregate() -> None:
    document = _document()
    document.core.opex_other_monthly.components = []

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert "core.opex_other_monthly is an unexplained aggregate and requires components." in (
        computed.errors
    )


def test_subscription_recurring_blocks_mixed_currencies() -> None:
    document = _document()
    document.core.opex_rent_utilities_monthly.currency = "EUR"

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert "money inputs use mixed currencies: EUR, USD." in computed.errors


def test_subscription_recurring_can_derive_churn_from_retention() -> None:
    document = _document()
    assert document.customer_dynamics is not None
    document.customer_dynamics.monthly_churn_rate = Parameter[float]()
    document.customer_dynamics.monthly_retention_rate = _rate(0.95)

    result = calculate_subscription_recurring(
        document,
        projection_months=1,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    assert computed.monthly_rows[0].churned == pytest.approx(5.0)


def test_subscription_recurring_blocks_conflicting_churn_and_retention() -> None:
    document = _document()
    assert document.customer_dynamics is not None
    document.customer_dynamics.monthly_retention_rate = _rate(0.90)

    result = calculate_subscription_recurring(
        document,
        projection_months=1,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert (
        "customer_dynamics.monthly_churn_rate conflicts with "
        "customer_dynamics.monthly_retention_rate."
    ) in computed.errors


def test_subscription_recurring_marks_ltv_unavailable_when_churn_is_zero() -> None:
    document = _document()
    assert document.customer_dynamics is not None
    document.customer_dynamics.monthly_churn_rate = _rate(0.0)

    result = calculate_subscription_recurring(
        document,
        projection_months=1,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    assert computed.summary.ltv.status == ParameterStatus.UNAVAILABLE
    assert computed.summary.ltv.notes == "monthly churn is zero."
    assert result.computed is not None
    assert result.computed.ltv is None


def test_subscription_recurring_marks_cac_metrics_not_applicable_without_paid_acquisition() -> None:
    document = _document()
    document.core.opex_marketing_monthly = _money(
        0.0,
        unit="money/month",
        components=False,
    )
    assert document.customer_dynamics is not None
    document.customer_dynamics.acquisition_cost_per_customer = Parameter[float]()

    result = calculate_subscription_recurring(
        document,
        projection_months=1,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    assert computed.monthly_rows[0].new_paid == 0.0
    assert computed.summary.ltv_to_cac_ratio.status == ParameterStatus.NOT_APPLICABLE
    assert computed.summary.cac_payback_months.status == ParameterStatus.NOT_APPLICABLE


def _document() -> BusinessDocument:
    document = BusinessDocument.empty()
    stream = document.revenue_streams[0]
    stream.price_per_unit = _money(50.0, unit="money/month")
    stream.units_per_month_initial = _number(100.0, unit="subscribers")
    stream.variable_cost_per_unit = _money(10.0, unit="money/subscriber")
    stream.growth_rate_monthly = _rate(0.10)

    assert document.customer_dynamics is not None
    document.customer_dynamics.monthly_churn_rate = _rate(0.05)
    document.customer_dynamics.acquisition_cost_per_customer = _money(
        100.0,
        unit="money/subscriber",
    )

    document.core.opex_salaries_monthly = _money(
        2000.0,
        unit="money/month",
        components=True,
    )
    document.core.opex_rent_utilities_monthly = _money(500.0, unit="money/month")
    document.core.opex_software_tools_monthly = _money(100.0, unit="money/month")
    document.core.opex_marketing_monthly = _money(
        1000.0,
        unit="money/month",
        components=True,
    )
    document.core.opex_other_monthly = _money(
        100.0,
        unit="money/month",
        components=True,
    )
    document.core.founding_capital = _money(10_000.0, unit="money")
    document.core.capex_initial = _money(0.0, unit="money", components=False)
    document.core.effective_tax_rate = _rate(0.20)
    return document


def _subscription_computed(document: BusinessDocument) -> SubscriptionRecurringComputed:
    assert document.computed is not None
    assert document.computed.subscription_recurring is not None
    return document.computed.subscription_recurring


def _money(
    value: float,
    *,
    unit: str,
    currency: str = "USD",
    components: bool = False,
) -> Parameter[float]:
    parameter = _number(value, unit=unit, currency=currency)
    if components:
        parameter.components = [
            ParameterComponent(
                key="line_item",
                value=AtomicParameter[float](
                    value=value,
                    unit=unit,
                    currency=currency,
                    source=SourceType.USER,
                    confidence=0.9,
                ),
            )
        ]
    return parameter


def _rate(value: float) -> Parameter[float]:
    return _number(value, unit="fraction")


def _number(
    value: float,
    *,
    unit: str,
    currency: str | None = None,
) -> Parameter[float]:
    return Parameter[float](
        value=value,
        unit=unit,
        currency=currency,
        source=SourceType.USER,
        confidence=0.8,
        status=ParameterStatus.FOUND,
    )
