"""Calculator-filled computed metrics for the shared business document."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class CalculationContext(BaseModel):
    calculator_version: str
    input_revision: int
    fx_rate_date: date | None = None
    fx_rate_refs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ComputedMetrics(BaseModel):
    calculation_context: CalculationContext | None = None
    monthly_revenue_projection: list[float] | None = None
    monthly_costs_projection: list[float] | None = None
    monthly_net_cash_projection: list[float] | None = None
    break_even_month: int | None = None
    runway_months: float | None = None
    ltv: float | None = None
    ltv_to_cac_ratio: float | None = None
    payback_period_months: float | None = None


__all__ = ["CalculationContext", "ComputedMetrics"]
