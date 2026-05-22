"""Computed output contract for subscription-recurring calculators."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator

from venturescope.contracts.calculation_context import CalculationContext
from venturescope.contracts.parameters import ConfidenceLabel, Parameter, _coerce_confidence_label
from venturescope.contracts.uncertainty import UncertaintyRangeSource


class CalculatorRunStatus(str, Enum):
    """Overall state of a calculator run."""

    SUCCESS = "SUCCESS"
    BLOCKED = "BLOCKED"
    PARTIAL = "PARTIAL"


class SubscriptionRecurringTiming(BaseModel):
    base_case_elapsed_ms: float | None = None
    tornado_elapsed_ms: float | None = None
    monte_carlo_elapsed_ms: float | None = None
    total_elapsed_ms: float | None = None


class SubscriptionRecurringInputUsed(BaseModel):
    path: str
    value: float | int | str | bool | None = None
    unit: str | None = None
    currency: str | None = None
    source: str | None = None
    source_ref: str | None = None
    confidence: ConfidenceLabel | None = None
    status: str | None = None
    has_components: bool = False
    range_source: UncertaintyRangeSource | None = None

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, value: object) -> ConfidenceLabel | None:
        # Back-compat: старые snapshot'ы хранят ``confidence`` как float
        # (0.9 / 0.6 / 0.3). Контракт теперь — метка; коэрцим теми же бакетами,
        # что и ``AtomicParameter.confidence``.
        return _coerce_confidence_label(value)


class SubscriptionRecurringSummary(BaseModel):
    ending_subscribers: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    ending_mrr: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    ending_cash: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    gross_margin_pct: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    gross_margin_per_subscriber: Parameter[float] = Field(
        default_factory=lambda: Parameter[float]()
    )
    monthly_retention_rate: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    avg_customer_lifetime_months: Parameter[float] = Field(
        default_factory=lambda: Parameter[float]()
    )
    ltv: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    ltv_to_cac_ratio: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    cac_payback_months: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    break_even_month: Parameter[int] = Field(default_factory=lambda: Parameter[int]())
    cash_out_month: Parameter[int] = Field(default_factory=lambda: Parameter[int]())
    payback_period_months: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    runway_months: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    minimum_capital_required: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    funding_gap_to_break_even: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    target_buffer_capital: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    median_burn_multiple: Parameter[float] = Field(default_factory=lambda: Parameter[float]())


class SubscriptionRecurringMonthlyRow(BaseModel):
    month: int
    subscribers_start: float
    new_paid: float
    new_organic: float
    churned: float
    net_adds: float
    subscribers_end: float
    mrr_end: float
    recognized_revenue: float
    variable_cost: float
    fixed_opex: float
    total_cost: float
    tax: float
    net_cash_flow: float
    cash_balance: float
    burn_multiple: float | None = None


class SubscriptionRecurringTornadoRow(BaseModel):
    input_path: str
    metric_name: str
    base_value: float | None = None
    low_input_value: float
    high_input_value: float
    low_metric_value: float | None = None
    high_metric_value: float | None = None
    delta_abs: float | None = None
    range_source: UncertaintyRangeSource


class MonteCarloMetricSummary(BaseModel):
    metric_name: str
    p05: float | None = None
    p50: float | None = None
    p95: float | None = None
    mean: float | None = None


class SubscriptionRecurringMonteCarloSummary(BaseModel):
    runs: int
    random_seed: int
    probability_cashout_within_projection: float | None = None
    probability_cashout_before_target: float | None = None
    probability_break_even_before_cashout: float | None = None
    target_runway_months: int | None = None
    parameters_varied: list[str] = Field(default_factory=list)
    metrics: list[MonteCarloMetricSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SubscriptionRecurringComputed(BaseModel):
    status: CalculatorRunStatus
    calculation_context: CalculationContext | None = None
    inputs_used: list[SubscriptionRecurringInputUsed] = Field(default_factory=list)
    summary: SubscriptionRecurringSummary = Field(default_factory=SubscriptionRecurringSummary)
    monthly_rows: list[SubscriptionRecurringMonthlyRow] = Field(default_factory=list)
    tornado: list[SubscriptionRecurringTornadoRow] = Field(default_factory=list)
    monte_carlo: SubscriptionRecurringMonteCarloSummary | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    timing: SubscriptionRecurringTiming = Field(default_factory=SubscriptionRecurringTiming)


__all__ = [
    "CalculatorRunStatus",
    "MonteCarloMetricSummary",
    "SubscriptionRecurringComputed",
    "SubscriptionRecurringInputUsed",
    "SubscriptionRecurringMonthlyRow",
    "SubscriptionRecurringMonteCarloSummary",
    "SubscriptionRecurringSummary",
    "SubscriptionRecurringTiming",
    "SubscriptionRecurringTornadoRow",
]
