"""Top-level universal business schema."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, Field

from venturescope.schema.base import Parameter, ParameterStatus
from venturescope.schema.computed import ComputedMetrics
from venturescope.schema.core import CoreSchema
from venturescope.schema.customer_dynamics import CustomerDynamics
from venturescope.schema.revenue import RevenueStream


class BusinessSchema(BaseModel):
    core: CoreSchema = Field(default_factory=CoreSchema)
    revenue_streams: list[RevenueStream] = Field(
        default_factory=lambda: [RevenueStream()],
        min_length=1,
    )
    customer_dynamics: CustomerDynamics | None = None
    computed: ComputedMetrics | None = None
    domain_profile_name: str | None = None

    @classmethod
    def empty(cls) -> BusinessSchema:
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
