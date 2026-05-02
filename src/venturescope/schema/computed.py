"""Calculator-filled computed metrics placeholder."""

from __future__ import annotations

from pydantic import BaseModel


class ComputedMetrics(BaseModel):
    monthly_revenue_projection: list[float] | None = None
    monthly_costs_projection: list[float] | None = None
    monthly_net_cash_projection: list[float] | None = None
    break_even_month: int | None = None
    runway_months: float | None = None
    ltv: float | None = None
    ltv_to_cac_ratio: float | None = None
    payback_period_months: float | None = None
