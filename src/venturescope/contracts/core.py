"""Core business parameters shared by every domain."""

from __future__ import annotations

from typing import TypeVar, cast

from pydantic import BaseModel, Field

from venturescope.contracts.parameters import Parameter

T = TypeVar("T")


def _empty_param(_type_arg: type[T]) -> Parameter[T]:
    """Factory helper for Parameter defaults. Reduces boilerplate in models."""

    parameter_cls = cast(type[Parameter[T]], Parameter)
    return Field(default_factory=lambda: parameter_cls())


class CoreSchema(BaseModel):
    """Core business parameters shared by every domain."""

    region: Parameter[str] = _empty_param(str)
    currency: Parameter[str] = _empty_param(str)
    launch_horizon_months: Parameter[int] = _empty_param(int)

    team_size: Parameter[int] = _empty_param(int)
    avg_salary_monthly: Parameter[float] = _empty_param(float)

    founding_capital: Parameter[float] = _empty_param(float)
    target_runway_months: Parameter[int] = _empty_param(int)

    capex_initial: Parameter[float] = _empty_param(float)

    opex_salaries_monthly: Parameter[float] = _empty_param(float)
    opex_rent_utilities_monthly: Parameter[float] = _empty_param(float)
    opex_software_tools_monthly: Parameter[float] = _empty_param(float)
    opex_marketing_monthly: Parameter[float] = _empty_param(float)
    opex_other_monthly: Parameter[float] = _empty_param(float)

    effective_tax_rate: Parameter[float] = _empty_param(float)


__all__ = ["CoreSchema"]
