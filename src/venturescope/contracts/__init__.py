"""Shared business document contract models."""

from __future__ import annotations

from venturescope.contracts.business import BusinessDocument, BusinessSchema
from venturescope.contracts.computed import CalculationContext, ComputedMetrics
from venturescope.contracts.computed_subscription import (
    CalculatorRunStatus,
    MonteCarloMetricSummary,
    SubscriptionRecurringComputed,
    SubscriptionRecurringInputUsed,
    SubscriptionRecurringMonteCarloSummary,
    SubscriptionRecurringMonthlyRow,
    SubscriptionRecurringSummary,
    SubscriptionRecurringTiming,
    SubscriptionRecurringTornadoRow,
)
from venturescope.contracts.core import CoreSchema
from venturescope.contracts.customer_dynamics import CustomerDynamics
from venturescope.contracts.field_docs import (
    PROFILE_FIELD_DOCS,
    ContributingSource,
    field_doc_for,
)
from venturescope.contracts.ownership import SchemaActor
from venturescope.contracts.parameters import (
    AtomicParameter,
    ConfidenceLabel,
    Formula,
    FormulaComponent,
    Parameter,
    ParameterAggregation,
    ParameterComponent,
    ParameterStatus,
    SourceType,
    confidence_label_to_float,
)
from venturescope.contracts.patches import (
    BusinessSchemaPatch,
    FieldPatch,
    SchemaPatchResult,
    apply_schema_patch,
)
from venturescope.contracts.profiles import (
    AcquisitionComponent,
    AcquisitionMode,
    FieldAcquisition,
    FieldImpact,
    FieldPolicy,
    ProfileSpec,
    load_all_profile_specs,
    load_profile_spec,
)
from venturescope.contracts.revenue import RevenueStream
from venturescope.contracts.uncertainty import (
    CONFIDENCE_WIDTH_BANDS,
    UncertaintyRange,
    UncertaintyRangeSource,
    build_uncertainty_range,
    combine_confidences,
    confidence_to_relative_width,
)

__all__ = [
    "BusinessDocument",
    "BusinessSchema",
    "BusinessSchemaPatch",
    "AcquisitionComponent",
    "AcquisitionMode",
    "CalculationContext",
    "CalculatorRunStatus",
    "ComputedMetrics",
    "ContributingSource",
    "CoreSchema",
    "CustomerDynamics",
    "FieldAcquisition",
    "FieldImpact",
    "FieldPatch",
    "FieldPolicy",
    "Formula",
    "FormulaComponent",
    "AtomicParameter",
    "ConfidenceLabel",
    "PROFILE_FIELD_DOCS",
    "Parameter",
    "ParameterAggregation",
    "ParameterComponent",
    "ParameterStatus",
    "ProfileSpec",
    "RevenueStream",
    "SchemaActor",
    "SchemaPatchResult",
    "SourceType",
    "MonteCarloMetricSummary",
    "SubscriptionRecurringComputed",
    "SubscriptionRecurringInputUsed",
    "SubscriptionRecurringMonthlyRow",
    "SubscriptionRecurringMonteCarloSummary",
    "SubscriptionRecurringSummary",
    "SubscriptionRecurringTiming",
    "SubscriptionRecurringTornadoRow",
    "CONFIDENCE_WIDTH_BANDS",
    "UncertaintyRange",
    "UncertaintyRangeSource",
    "apply_schema_patch",
    "build_uncertainty_range",
    "combine_confidences",
    "confidence_label_to_float",
    "confidence_to_relative_width",
    "field_doc_for",
    "load_all_profile_specs",
    "load_profile_spec",
]
