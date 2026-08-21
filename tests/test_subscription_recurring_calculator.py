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
    SubscriptionRecurringTornadoRow,
    UncertaintyRangeSource,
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
    # combine_confidences берёт минимальную метку; 0.8 (high) и 0.9 (high) → high.
    assert computed.summary.ending_cash.confidence == "high"
    assert computed.summary.runway_months.status == ParameterStatus.UNAVAILABLE
    assert computed.summary.runway_months.notes == (
        "Cash does not run out within the projection horizon."
    )

    # V1 survival metrics.
    assert computed.summary.minimum_capital_required.value == pytest.approx(10000.0)
    assert computed.summary.funding_gap_to_break_even.value == pytest.approx(0.0)
    assert computed.summary.target_buffer_capital.value == pytest.approx(21100.0)  # 10000 + 3*3700
    assert computed.summary.cash_out_month.status == ParameterStatus.UNAVAILABLE

    price_input = next(
        input_used
        for input_used in computed.inputs_used
        if input_used.path == "revenue_streams[0].price_per_unit"
    )
    assert price_input.range_source == UncertaintyRangeSource.CONFIDENCE_POLICY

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
    assert result.computed.minimum_capital_required == pytest.approx(10000.0)
    assert result.computed.funding_gap_to_break_even == pytest.approx(0.0)


def test_subscription_recurring_no_organic_adds_uses_paid_only() -> None:
    document = _document()
    document.revenue_streams[0].organic_new_subscribers_per_month = Parameter[float]()

    result = calculate_subscription_recurring(
        document,
        projection_months=1,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    first_row = computed.monthly_rows[0]
    assert first_row.new_paid == 10.0
    assert first_row.new_organic == 0.0
    assert first_row.subscribers_end == 105.0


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


def test_subscription_recurring_accepts_direct_user_aggregate() -> None:
    """The exact production-failure shape: a grounded USER total with no
    components must be accepted, not blocked into an ask-user loop.

    ADR-0007 supersedes ADR-0005 §E for grounded sources — a single grounded
    number is a valid *direct* total; decomposition is optional (ADR-0006 §D).
    """
    document = _document()
    document.core.opex_other_monthly.components = []
    assert document.core.opex_other_monthly.source == SourceType.USER
    assert (document.core.opex_other_monthly.value or 0) > 0

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS", computed.errors


@pytest.mark.parametrize(
    "path",
    [
        "revenue_streams[0].variable_cost_per_unit",
        "core.opex_salaries_monthly",
        "core.opex_marketing_monthly",
        "core.opex_other_monthly",
        "core.capex_initial",
    ],
)
def test_subscription_recurring_accepts_direct_grounded_aggregate(path: str) -> None:
    """Whole-class lock: for every former component_sum field, a grounded
    direct value with an empty components list is accepted. This is a general
    mechanism (no per-field branch), not a per-case patch.
    """
    document = _document()
    parameter = _param_at(document, path)
    parameter.value = 25.0
    parameter.components = []
    parameter.source = SourceType.USER
    parameter.status = ParameterStatus.FOUND

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS", computed.errors


def test_subscription_recurring_blocks_default_aggregate_without_components() -> None:
    """Anti-masquerade survives the relaxation: an UNSOURCED/DEFAULT aggregate
    with no components is still blocked by the source guard (ADR-0005 §E intent
    for non-grounded values is preserved — only the grounded case is relaxed).
    """
    document = _document()
    document.core.opex_other_monthly.components = []
    document.core.opex_other_monthly.source = SourceType.DEFAULT

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert (
        "core.opex_other_monthly uses a default value; explicit planner input is required."
        in computed.errors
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


def test_subscription_recurring_blocks_multiple_revenue_streams() -> None:
    from venturescope.contracts import RevenueStream

    document = _document()
    document.revenue_streams.append(RevenueStream())

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert any("single revenue stream" in e for e in computed.errors)


def test_subscription_recurring_treats_initial_subscribers_as_at_launch() -> None:
    """``units_per_month_initial`` is interpreted as the at-launch count even when
    ``launch_horizon_months > 0``. Pre-launch months stay zeroed; the launch month
    seeds ``subscribers_start`` with the configured initial value.
    """
    document = _document()
    document.core.launch_horizon_months = Parameter[int](
        value=3,
        unit="month",
        source=SourceType.USER,
        confidence="high",
        status=ParameterStatus.FOUND,
    )

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    monthly = computed.monthly_rows
    # Pre-launch months: no subscribers, no revenue.
    for row in monthly[:3]:
        assert row.subscribers_start == 0.0
        assert row.recognized_revenue == 0.0
    # Launch month: subscribers_start matches the configured initial value.
    initial_value = float(document.revenue_streams[0].units_per_month_initial.value or 0.0)
    assert monthly[3].subscribers_start == initial_value


def test_subscription_recurring_launch_horizon_pre_launch_months_have_no_revenue() -> None:
    document = _document()
    document.revenue_streams[0].units_per_month_initial = _number(0.0, unit="subscribers")
    document.core.launch_horizon_months = Parameter[int](
        value=2,
        unit="month",
        source=SourceType.USER,
        confidence="high",
        status=ParameterStatus.FOUND,
    )

    result = calculate_subscription_recurring(
        document,
        projection_months=4,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    assert len(computed.monthly_rows) == 4

    # Pre-launch months have no revenue or subscribers.
    for month_idx in [0, 1]:
        row = computed.monthly_rows[month_idx]
        assert row.recognized_revenue == 0.0
        assert row.subscribers_end == 0.0
        assert row.net_cash_flow < 0  # OPEX still burns

    # First operating month starts from active_subscribers_initial=0 + new adds.
    third_row = computed.monthly_rows[2]
    assert third_row.subscribers_start == 0.0
    assert third_row.new_paid == 10.0  # marketing 1000 / cac 100
    assert third_row.new_organic == 10.0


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


def test_subscription_recurring_tornado_uses_confidence_policy_ranges() -> None:
    document = _document()

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    row = _tornado_row(
        computed.tornado,
        input_path="revenue_streams[0].price_per_unit",
        metric_name="ending_cash",
    )
    assert row.low_input_value == pytest.approx(45.0)
    assert row.high_input_value == pytest.approx(55.0)
    assert row.range_source == UncertaintyRangeSource.CONFIDENCE_POLICY
    assert row.delta_abs is not None
    assert row.delta_abs > 0


def test_subscription_recurring_tornado_valid_range_overrides_confidence_policy() -> None:
    document = _document()
    document.revenue_streams[0].price_per_unit.valid_range = (40.0, 70.0)

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    row = _tornado_row(
        computed.tornado,
        input_path="revenue_streams[0].price_per_unit",
        metric_name="ending_cash",
    )
    assert row.low_input_value == 40.0
    assert row.high_input_value == 70.0
    assert row.range_source == UncertaintyRangeSource.VALID_RANGE


def test_subscription_recurring_tornado_sorted_by_minimum_capital_required_first() -> None:
    document = _document()

    result = calculate_subscription_recurring(
        document,
        projection_months=6,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    # The first rows should be minimum_capital_required metric rows.
    min_cap_rows = [r for r in computed.tornado if r.metric_name == "minimum_capital_required"]
    assert len(min_cap_rows) > 0
    # All minimum_capital_required rows appear before any lower-priority row
    # with a higher delta (they're sorted: primary metric first, then delta desc).
    first_other_index = next(
        i for i, r in enumerate(computed.tornado) if r.metric_name != "minimum_capital_required"
    )
    last_primary_index = max(
        i for i, r in enumerate(computed.tornado) if r.metric_name == "minimum_capital_required"
    )
    assert last_primary_index < first_other_index


def test_subscription_recurring_tornado_does_not_vary_founding_capital_or_marketing() -> None:
    document = _document()

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    varied_paths = {row.input_path for row in computed.tornado}
    assert "core.founding_capital" not in varied_paths
    assert "core.opex_marketing_monthly" not in varied_paths


def test_subscription_recurring_monte_carlo_is_reproducible_with_seed() -> None:
    document = _document()
    document.core.target_runway_months = Parameter[int](
        value=3,
        unit="month",
        source=SourceType.USER,
        confidence="high",
        status=ParameterStatus.FOUND,
    )

    first = calculate_subscription_recurring(
        document,
        projection_months=6,
        monte_carlo_runs=200,
        random_seed=7,
    )
    second = calculate_subscription_recurring(
        document,
        projection_months=6,
        monte_carlo_runs=200,
        random_seed=7,
    )

    first_mc = _subscription_computed(first).monte_carlo
    second_mc = _subscription_computed(second).monte_carlo
    assert first_mc is not None
    assert second_mc is not None
    assert first_mc.model_dump() == second_mc.model_dump()
    assert first_mc.runs == 200
    assert first_mc.random_seed == 7
    assert first_mc.target_runway_months == 3
    assert first_mc.probability_cashout_within_projection is not None
    assert first_mc.probability_cashout_before_target is not None
    assert {metric.metric_name for metric in first_mc.metrics} == {
        "ending_cash",
        "runway_months",
        "break_even_month",
        "minimum_capital_required",
        "ltv_to_cac_ratio",
    }
    assert len(first_mc.parameters_varied) > 0


def test_subscription_recurring_blocks_price_per_unit_zero() -> None:
    document = _document()
    document.revenue_streams[0].price_per_unit = _money(0.0, unit="money/month")

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert "revenue_streams[0].price_per_unit must be greater than zero." in computed.errors


def test_subscription_recurring_blocks_missing_currency() -> None:
    document = _document()
    document.revenue_streams[0].price_per_unit.currency = None

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert "revenue_streams[0].price_per_unit is missing currency." in computed.errors


def test_subscription_recurring_marks_unit_economics_unavailable_with_negative_gross_margin() -> (
    None
):
    document = _document()
    document.revenue_streams[0].variable_cost_per_unit = _money(
        60.0, unit="money/subscriber", components=True
    )

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    assert computed.summary.ltv.status == ParameterStatus.UNAVAILABLE
    assert computed.summary.ltv_to_cac_ratio.status == ParameterStatus.UNAVAILABLE
    assert computed.summary.cac_payback_months.status == ParameterStatus.UNAVAILABLE


def test_subscription_recurring_calculates_runway_interpolation() -> None:
    document = _document()
    document.revenue_streams[0].units_per_month_initial = _number(10.0, unit="subscribers")
    document.revenue_streams[0].organic_new_subscribers_per_month = Parameter[float]()
    document.core.founding_capital = _money(1000.0, unit="money")

    result = calculate_subscription_recurring(
        document,
        projection_months=6,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    assert computed.summary.runway_months.value is not None
    assert 0 < computed.summary.runway_months.value < 1
    assert computed.summary.runway_months.notes is None
    assert result.computed is not None
    assert result.computed.runway_months == pytest.approx(1000 / 3110, rel=1e-3)


def test_subscription_recurring_blocks_target_runway_beyond_projection() -> None:
    document = _document()
    document.core.target_runway_months = Parameter[int](
        value=24,
        unit="month",
        source=SourceType.USER,
        confidence="high",
        status=ParameterStatus.FOUND,
    )

    result = calculate_subscription_recurring(
        document,
        projection_months=12,
        monte_carlo_runs=200,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "BLOCKED"
    assert "core.target_runway_months cannot exceed projection_months." in computed.errors


def test_subscription_recurring_minimum_capital_required_when_cash_dips_negative() -> None:
    # Low capital scenario: cash dips negative in early months.
    document = _document()
    document.revenue_streams[0].units_per_month_initial = _number(0.0, unit="subscribers")
    document.core.founding_capital = _money(100.0, unit="money")  # very low capital

    result = calculate_subscription_recurring(
        document,
        projection_months=6,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    min_cap = computed.summary.minimum_capital_required.value
    assert min_cap is not None
    assert min_cap > 100.0  # more than starting capital needed


def test_subscription_recurring_cash_out_month_set_when_cash_goes_negative() -> None:
    document = _document()
    document.revenue_streams[0].units_per_month_initial = _number(0.0, unit="subscribers")
    document.core.founding_capital = _money(100.0, unit="money")

    result = calculate_subscription_recurring(
        document,
        projection_months=6,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    assert computed.summary.cash_out_month.value is not None
    assert computed.summary.cash_out_month.value == 1  # cash-out in first month


def test_subscription_recurring_structural_warnings_always_present() -> None:
    document = _document()

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    warning_text = " ".join(computed.warnings)
    assert "flat monthly spend" in warning_text
    assert "Cohort retention not modeled" in warning_text
    assert "Annual/prepaid billing not modeled" in warning_text
    assert "CAC modeled as constant" in warning_text  # because paid acquisition is active


def test_subscription_recurring_ltv_to_cac_warning_at_threshold_3() -> None:
    # Set CAC high enough to bring LTV:CAC below 3.
    document = _document()
    assert document.customer_dynamics is not None
    # LTV = 40 / 0.05 = 800; CAC = 300 → LTV:CAC = 2.67 < 3
    document.customer_dynamics.acquisition_cost_per_customer = _money(
        300.0, unit="money/subscriber"
    )

    result = calculate_subscription_recurring(
        document,
        projection_months=3,
        monte_carlo_runs=0,
        random_seed=42,
    )

    computed = _subscription_computed(result)
    assert computed.status == "SUCCESS"
    assert computed.summary.ltv_to_cac_ratio.value == pytest.approx(800 / 300, rel=1e-3)
    assert any("3:1" in w for w in computed.warnings)


def _document() -> BusinessDocument:
    document = BusinessDocument.empty()
    stream = document.revenue_streams[0]
    stream.price_per_unit = _money(50.0, unit="money/month")
    stream.units_per_month_initial = _number(100.0, unit="subscribers")
    stream.variable_cost_per_unit = _money(10.0, unit="money/subscriber", components=True)
    stream.organic_new_subscribers_per_month = _number(10.0, unit="subscribers/month")

    assert document.customer_dynamics is not None
    document.customer_dynamics.monthly_churn_rate = _rate(5.0)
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
    document.core.opex_marketing_monthly = _money(
        1000.0,
        unit="money/month",
        components=True,
    )
    document.core.opex_other_monthly = _money(
        200.0,
        unit="money/month",
        components=True,
    )
    document.core.fixed_serving_cost_monthly = _money(0.0, unit="money/month")
    document.core.founding_capital = _money(10_000.0, unit="money")
    document.core.capex_initial = _money(0.0, unit="money", components=False)
    document.core.effective_tax_rate = _rate(20.0)
    return document


def _param_at(document: BusinessDocument, path: str) -> Parameter[float]:
    """Resolve a Parameter by the dot-path used in the calculator's validation."""
    if path == "revenue_streams[0].variable_cost_per_unit":
        return document.revenue_streams[0].variable_cost_per_unit
    return getattr(document.core, path.removeprefix("core."))


def _subscription_computed(document: BusinessDocument) -> SubscriptionRecurringComputed:
    assert document.computed is not None
    assert document.computed.subscription_recurring is not None
    return document.computed.subscription_recurring


def _tornado_row(
    rows: list[SubscriptionRecurringTornadoRow],
    *,
    input_path: str,
    metric_name: str,
) -> SubscriptionRecurringTornadoRow:
    for row in rows:
        if row.input_path == input_path and row.metric_name == metric_name:
            return row
    raise AssertionError(f"missing tornado row for {input_path} / {metric_name}")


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
                    confidence="high",
                ),
            )
        ]
    return parameter


def _rate(value: float) -> Parameter[float]:
    """Build a Parameter for a percent rate (0-100). Calculator divides by 100 internally."""
    return _number(value, unit="percent")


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
        confidence="high",
        status=ParameterStatus.FOUND,
    )
