"""Revenue stream parameters for the shared business document contract."""

from __future__ import annotations

from pydantic import BaseModel, Field

from venturescope.contracts.parameters import GrowthPattern, Parameter


class RevenueStream(BaseModel):
    name: Parameter[str] = Field(default_factory=lambda: Parameter[str]())
    unit_name: Parameter[str] = Field(default_factory=lambda: Parameter[str]())
    price_per_unit: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    units_per_month_initial: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    growth_pattern: Parameter[GrowthPattern] = Field(
        default_factory=lambda: Parameter[GrowthPattern]()
    )
    growth_rate_monthly: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    organic_new_subscribers_per_month: Parameter[float] = Field(
        default_factory=lambda: Parameter[float]()
    )
    variable_cost_per_unit: Parameter[float] = Field(default_factory=lambda: Parameter[float]())


__all__ = ["RevenueStream"]
