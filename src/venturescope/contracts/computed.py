"""Calculator-filled computed metrics for the shared business document."""

from __future__ import annotations

from pydantic import BaseModel

from venturescope.contracts.calculation_context import CalculationContext
from venturescope.contracts.computed_subscription import SubscriptionRecurringComputed


class ComputedMetrics(BaseModel):
    calculation_context: CalculationContext | None = None
    subscription_recurring: SubscriptionRecurringComputed | None = None
    monthly_revenue_projection: list[float] | None = None
    monthly_costs_projection: list[float] | None = None
    monthly_net_cash_projection: list[float] | None = None
    break_even_month: int | None = None
    runway_months: float | None = None
    ltv: float | None = None
    ltv_to_cac_ratio: float | None = None
    payback_period_months: float | None = None
    minimum_capital_required: float | None = None
    funding_gap_to_break_even: float | None = None


__all__ = ["CalculationContext", "ComputedMetrics", "SubscriptionRecurringComputed"]
