"""Shared business document contract models."""

from __future__ import annotations

from venturescope.contracts.business import BusinessDocument, BusinessSchema
from venturescope.contracts.computed import CalculationContext, ComputedMetrics
from venturescope.contracts.core import CoreSchema
from venturescope.contracts.customer_dynamics import CustomerDynamics
from venturescope.contracts.ownership import SchemaActor
from venturescope.contracts.parameters import (
    GrowthPattern,
    Parameter,
    ParameterStatus,
    SourceType,
)
from venturescope.contracts.patches import (
    BusinessSchemaPatch,
    FieldPatch,
    SchemaPatchResult,
    apply_schema_patch,
)
from venturescope.contracts.profiles import (
    FieldImpact,
    FieldPolicy,
    ProfileSpec,
    load_all_profile_specs,
    load_profile_spec,
)
from venturescope.contracts.revenue import RevenueStream

__all__ = [
    "BusinessDocument",
    "BusinessSchema",
    "BusinessSchemaPatch",
    "CalculationContext",
    "ComputedMetrics",
    "CoreSchema",
    "CustomerDynamics",
    "FieldImpact",
    "FieldPatch",
    "FieldPolicy",
    "GrowthPattern",
    "Parameter",
    "ParameterStatus",
    "ProfileSpec",
    "RevenueStream",
    "SchemaActor",
    "SchemaPatchResult",
    "SourceType",
    "apply_schema_patch",
    "load_all_profile_specs",
    "load_profile_spec",
]
