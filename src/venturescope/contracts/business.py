"""Top-level shared business document contract."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Self

from pydantic import BaseModel, Field, model_validator

from venturescope.contracts.computed import ComputedMetrics
from venturescope.contracts.core import CoreSchema
from venturescope.contracts.customer_dynamics import CustomerDynamics
from venturescope.contracts.parameters import Parameter, ParameterStatus
from venturescope.contracts.revenue import RevenueStream


class BusinessDocument(BaseModel):
    schema_revision: int = 0
    input_revision: int = 0
    active_profile_name: str | None = None
    domain_profile_name: str | None = None
    core: CoreSchema = Field(default_factory=CoreSchema)
    revenue_streams: list[RevenueStream] = Field(
        default_factory=lambda: [RevenueStream()],
        min_length=1,
    )
    customer_dynamics: CustomerDynamics | None = None
    computed: ComputedMetrics | None = None

    @model_validator(mode="after")
    def sync_profile_names(self) -> Self:
        if self.active_profile_name and self.domain_profile_name:
            if self.active_profile_name != self.domain_profile_name:
                raise ValueError("active_profile_name and domain_profile_name must match")
            return self

        if self.active_profile_name and not self.domain_profile_name:
            self.domain_profile_name = self.active_profile_name
        elif self.domain_profile_name and not self.active_profile_name:
            self.active_profile_name = self.domain_profile_name
        return self

    @classmethod
    def empty(cls) -> Self:
        return cls(
            core=CoreSchema(),
            revenue_streams=[RevenueStream()],
            customer_dynamics=CustomerDynamics(),
        )

    def completeness(self) -> float:
        parameters = list(_iter_parameters(self))
        if not parameters:
            return 0.0

        found = sum(parameter.status != ParameterStatus.MISSING for parameter in parameters)
        return found / len(parameters)


BusinessSchema = BusinessDocument


def _iter_parameters(value: object) -> Iterable[Parameter[object]]:
    if isinstance(value, Parameter):
        yield value
        return

    if isinstance(value, BaseModel):
        for field_value in value.__dict__.values():
            yield from _iter_parameters(field_value)
        return

    if isinstance(value, list):
        for item in value:
            yield from _iter_parameters(item)


__all__ = ["BusinessDocument", "BusinessSchema"]
