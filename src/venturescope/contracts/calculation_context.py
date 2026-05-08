"""Shared context metadata for deterministic calculator outputs."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class CalculationContext(BaseModel):
    calculator_version: str
    input_revision: int
    projection_months: int | None = None
    monte_carlo_runs: int | None = None
    random_seed: int | None = None
    fx_rate_date: date | None = None
    fx_rate_refs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


__all__ = ["CalculationContext"]
