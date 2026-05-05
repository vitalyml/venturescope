"""Optional customer dynamics parameters."""

from __future__ import annotations

from pydantic import BaseModel, Field

from venturescope.contracts.parameters import Parameter


class CustomerDynamics(BaseModel):
    acquisition_cost_per_customer: Parameter[float] = Field(
        default_factory=lambda: Parameter[float]()
    )
    monthly_retention_rate: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    monthly_churn_rate: Parameter[float] = Field(default_factory=lambda: Parameter[float]())
    avg_customer_lifetime_months: Parameter[float] = Field(
        default_factory=lambda: Parameter[float]()
    )


__all__ = ["CustomerDynamics"]
