from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from venturescope.contracts import (
    AtomicParameter,
    BusinessDocument,
    BusinessSchema,
    BusinessSchemaPatch,
    CalculationContext,
    FieldPatch,
    Parameter,
    ParameterAggregation,
    ParameterComponent,
    ParameterStatus,
    SchemaActor,
    SourceType,
    UncertaintyRangeSource,
    apply_schema_patch,
    build_uncertainty_range,
    combine_confidences,
    confidence_to_relative_width,
    load_all_profile_specs,
    load_profile_spec,
)
from venturescope.schema.business import BusinessSchema as LegacyBusinessSchema


def test_business_schema_aliases_business_document() -> None:
    assert BusinessSchema is BusinessDocument
    assert LegacyBusinessSchema is BusinessDocument
    assert BusinessSchema.empty().model_dump() == BusinessDocument.empty().model_dump()


def test_parameter_currency_and_dates_validation() -> None:
    parameter = Parameter[float](
        value=100.0,
        unit="money/unit",
        currency="USD",
        source=SourceType.USER,
        confidence=0.95,
        updated_at=datetime(2026, 5, 5, 10, 30, tzinfo=UTC),
        effective_period_start=date(2024, 1, 1),
        effective_period_end=date(2024, 12, 31),
        period_label="2024",
    )

    dumped = parameter.model_dump(mode="json")
    assert dumped["currency"] == "USD"
    assert dumped["effective_period_start"] == "2024-01-01"
    assert dumped["effective_period_end"] == "2024-12-31"


@pytest.mark.parametrize("currency", ["usd", "US", "USDD"])
def test_parameter_rejects_invalid_currency(currency: str) -> None:
    with pytest.raises(ValidationError):
        Parameter(currency=currency)


def test_parameter_confidence_still_validates() -> None:
    with pytest.raises(ValidationError):
        Parameter(confidence=1.5)


def test_parameter_statuses_include_unavailable_and_not_applicable() -> None:
    assert Parameter(status=ParameterStatus.UNAVAILABLE).status == ParameterStatus.UNAVAILABLE
    assert Parameter(status=ParameterStatus.NOT_APPLICABLE).status == ParameterStatus.NOT_APPLICABLE


def test_parameter_can_store_one_level_components() -> None:
    parameter = Parameter[float](
        value=54_000,
        unit="money",
        currency="EUR",
        source=SourceType.CALCULATED,
        confidence=0.74,
        aggregation=ParameterAggregation.SUM,
        components_aggregation_valid=True,
        components=[
            ParameterComponent(
                key="renovation",
                label=AtomicParameter[str](
                    value="Renovation",
                    source=SourceType.USER,
                    confidence=0.95,
                ),
                value=AtomicParameter[float](
                    value=30_000,
                    unit="money",
                    currency="EUR",
                    source=SourceType.USER,
                    confidence=0.8,
                ),
            ),
            ParameterComponent(
                key="coffee_machine",
                label=AtomicParameter[str](value="Coffee machine", source=SourceType.USER),
                value=AtomicParameter[float](
                    value=12_000,
                    unit="money",
                    currency="EUR",
                    source=SourceType.WEB,
                    source_ref="vendor_quote:coffee_machine",
                    confidence=0.72,
                ),
                attributes={
                    "vendor": AtomicParameter[str | int | float | bool](
                        value="La Marzocco",
                        source=SourceType.WEB,
                        confidence=0.7,
                    )
                },
            ),
        ],
    )

    assert parameter.value == 54_000
    assert parameter.aggregation == ParameterAggregation.SUM
    assert parameter.components_aggregation_valid is True
    assert parameter.components[0].value.value == 30_000
    assert parameter.components[0].value.source == SourceType.USER
    assert parameter.components[1].attributes["vendor"].value == "La Marzocco"
    assert not hasattr(parameter.components[0].value, "components")


def test_acquisition_patch_can_decompose_capex_parameter() -> None:
    document = BusinessDocument.empty()
    patch = BusinessSchemaPatch(
        actor=SchemaActor.ACQUISITION,
        changes=[
            FieldPatch(
                path="core.capex_initial",
                payload={
                    "value": 54_000,
                    "unit": "money",
                    "currency": "EUR",
                    "source": "CALCULATED",
                    "confidence": 0.74,
                    "status": "CALCULATED",
                    "aggregation": "SUM",
                    "components": [
                        {
                            "key": "renovation",
                            "label": {
                                "value": "Renovation",
                                "source": "USER",
                                "confidence": 0.95,
                            },
                            "value": {
                                "value": 30_000,
                                "unit": "money",
                                "currency": "EUR",
                                "source": "USER",
                                "confidence": 0.8,
                            },
                        },
                        {
                            "key": "furniture",
                            "label": {"value": "Furniture", "source": "USER"},
                            "value": {
                                "value": 12_000,
                                "unit": "money",
                                "currency": "EUR",
                                "source": "DEFAULT",
                                "confidence": 0.55,
                            },
                        },
                    ],
                },
            )
        ],
    )

    result = apply_schema_patch(document, patch)

    assert result.accepted
    capex = result.new_document.core.capex_initial
    assert capex.value == 54_000
    assert capex.status == "CALCULATED"
    assert capex.aggregation == ParameterAggregation.SUM
    assert [component.key for component in capex.components] == ["renovation", "furniture"]
    assert capex.components[0].label.value == "Renovation"
    assert capex.components[0].value.value == 30_000
    assert capex.components[0].value.confidence == 0.8
    assert result.new_document.schema_revision == 1
    assert result.new_document.input_revision == 1


def test_patch_resets_component_aggregation_validity_when_components_change() -> None:
    document = BusinessDocument.empty()
    document.core.capex_initial = Parameter[float](
        value=42_000,
        unit="money",
        currency="EUR",
        source=SourceType.CALCULATED,
        aggregation=ParameterAggregation.SUM,
        components_aggregation_valid=True,
        components=[
            ParameterComponent(
                key="renovation",
                value=AtomicParameter[float](value=30_000, unit="money", currency="EUR"),
            )
        ],
    )
    payload = document.core.capex_initial.model_dump(mode="python")
    payload["value"] = 54_000
    payload["components"].append(
        {
            "key": "furniture",
            "value": {"value": 12_000, "unit": "money", "currency": "EUR"},
        }
    )
    payload["components_aggregation_valid"] = True
    patch = BusinessSchemaPatch(
        actor=SchemaActor.ACQUISITION,
        changes=[FieldPatch(path="core.capex_initial", payload=payload)],
    )

    result = apply_schema_patch(document, patch)

    assert result.accepted
    assert result.new_document.core.capex_initial.components_aggregation_valid is None


def test_patch_can_mark_component_aggregation_valid_after_components_are_stable() -> None:
    document = BusinessDocument.empty()
    document.core.capex_initial = Parameter[float](
        value=42_000,
        unit="money",
        currency="EUR",
        source=SourceType.CALCULATED,
        aggregation=ParameterAggregation.SUM,
        components=[
            ParameterComponent(
                key="renovation",
                value=AtomicParameter[float](value=30_000, unit="money", currency="EUR"),
            ),
            ParameterComponent(
                key="furniture",
                value=AtomicParameter[float](value=12_000, unit="money", currency="EUR"),
            ),
        ],
    )
    payload = document.core.capex_initial.model_dump(mode="python")
    payload["components_aggregation_valid"] = True
    patch = BusinessSchemaPatch(
        actor=SchemaActor.ACQUISITION,
        changes=[FieldPatch(path="core.capex_initial", payload=payload)],
    )

    result = apply_schema_patch(document, patch)

    assert result.accepted
    assert result.new_document.core.capex_initial.components_aggregation_valid is True


def test_profile_name_sync_from_legacy_field() -> None:
    document = BusinessDocument(domain_profile_name="subscription_recurring")

    assert document.active_profile_name == "subscription_recurring"
    assert document.domain_profile_name == "subscription_recurring"


def test_profile_name_sync_from_active_field() -> None:
    document = BusinessDocument(active_profile_name="project_contract")

    assert document.active_profile_name == "project_contract"
    assert document.domain_profile_name == "project_contract"


def test_profile_name_conflict_fails_validation() -> None:
    with pytest.raises(ValidationError):
        BusinessDocument(
            active_profile_name="subscription_recurring",
            domain_profile_name="project_contract",
        )


def test_profile_spec_loader_maps_legacy_keys() -> None:
    profile = load_profile_spec("subscription_recurring")

    assert profile.name == "subscription_recurring"
    assert profile.required_parameters
    assert profile.required_parameters == [
        "customer_dynamics.monthly_churn_rate",
        "revenue_streams[0].price_per_unit",
        "customer_dynamics.acquisition_cost_per_customer",
        "revenue_streams[0].units_per_month_initial",
        "core.opex_salaries_monthly",
    ]
    assert profile.question_order
    assert "revenue_streams[0].price_per_unit" in profile.active_parameters


def test_all_current_profiles_load_as_profile_specs() -> None:
    profiles = load_all_profile_specs()

    assert {profile.name for profile in profiles} >= {
        "generic",
        "marketplace_platform",
        "project_contract",
        "subscription_recurring",
        "transactional_retail",
        "unit_production",
    }


def test_router_patch_sets_profile_and_increments_input_revision() -> None:
    document = BusinessDocument.empty()
    patch = BusinessSchemaPatch(
        actor=SchemaActor.ROUTER,
        changes=[
            FieldPatch(path="active_profile_name", payload="subscription_recurring"),
        ],
    )

    result = apply_schema_patch(document, patch)

    assert result.accepted
    assert result.new_document.active_profile_name == "subscription_recurring"
    assert result.new_document.domain_profile_name == "subscription_recurring"
    assert result.new_document.schema_revision == 1
    assert result.new_document.input_revision == 1
    assert document.active_profile_name is None


def test_acquisition_patch_sets_input_parameter_and_increments_input_revision() -> None:
    document = BusinessDocument.empty()
    patch = BusinessSchemaPatch(
        actor=SchemaActor.ACQUISITION,
        changes=[
            FieldPatch(
                path="core.founding_capital",
                payload={
                    "value": 10_000,
                    "unit": "money",
                    "currency": "EUR",
                    "source": "USER",
                    "confidence": 0.9,
                },
            )
        ],
    )

    result = apply_schema_patch(document, patch)

    assert result.accepted
    founding_capital = result.new_document.core.founding_capital
    assert founding_capital.value == 10_000
    assert founding_capital.currency == "EUR"
    assert founding_capital.source == SourceType.USER
    assert result.new_document.schema_revision == 1
    assert result.new_document.input_revision == 1


@pytest.mark.parametrize(
    ("confidence", "expected_width"),
    [
        (0.95, 0.10),
        (0.80, 0.10),
        (0.79, 0.25),
        (0.60, 0.25),
        (0.59, 0.50),
        (0.40, 0.50),
        (0.39, 1.00),
        (0.00, 1.00),
    ],
)
def test_confidence_to_relative_width_uses_explicit_policy_bands(
    confidence: float,
    expected_width: float,
) -> None:
    assert confidence_to_relative_width(confidence) == expected_width


def test_missing_confidence_does_not_infer_uncertainty_range() -> None:
    assert confidence_to_relative_width(None) is None
    assert build_uncertainty_range(base=100.0, confidence=None) is None


def test_valid_range_overrides_confidence_policy() -> None:
    uncertainty_range = build_uncertainty_range(
        base=100.0,
        confidence=0.95,
        valid_range=(20.0, 300.0),
    )

    assert uncertainty_range is not None
    assert uncertainty_range.low == 20.0
    assert uncertainty_range.base == 100.0
    assert uncertainty_range.high == 300.0
    assert uncertainty_range.source == UncertaintyRangeSource.VALID_RANGE
    assert uncertainty_range.relative_width is None


def test_confidence_policy_builds_low_base_high_range() -> None:
    uncertainty_range = build_uncertainty_range(base=100.0, confidence=0.70)

    assert uncertainty_range is not None
    assert uncertainty_range.low == 75.0
    assert uncertainty_range.base == 100.0
    assert uncertainty_range.high == 125.0
    assert uncertainty_range.source == UncertaintyRangeSource.CONFIDENCE_POLICY
    assert uncertainty_range.relative_width == 0.25


def test_uncertainty_range_can_apply_semantic_bounds() -> None:
    uncertainty_range = build_uncertainty_range(
        base=0.05,
        confidence=0.20,
        lower_bound=0.0,
        upper_bound=1.0,
    )

    assert uncertainty_range is not None
    assert uncertainty_range.low == 0.0
    assert uncertainty_range.high == 0.10


def test_combine_confidences_returns_weakest_available_input_confidence() -> None:
    assert combine_confidences([0.95, 0.70, None, 0.80]) == 0.70
    assert combine_confidences([None, None]) is None


def test_acquisition_patch_creates_optional_customer_dynamics_section() -> None:
    document = BusinessDocument.empty()
    document.customer_dynamics = None
    patch = BusinessSchemaPatch(
        actor=SchemaActor.ACQUISITION,
        changes=[
            FieldPatch(
                path="customer_dynamics.monthly_churn_rate",
                payload={"value": 0.05, "unit": "fraction/month", "source": "USER"},
            )
        ],
    )

    result = apply_schema_patch(document, patch)

    assert result.accepted
    assert result.new_document.customer_dynamics is not None
    assert result.new_document.customer_dynamics.monthly_churn_rate.value == 0.05


def test_calculator_patch_sets_context_without_incrementing_input_revision() -> None:
    document = BusinessDocument.empty()
    document.input_revision = 7
    document.schema_revision = 7
    patch = BusinessSchemaPatch(
        actor=SchemaActor.CALCULATOR,
        changes=[
            FieldPatch(
                path="computed.calculation_context",
                payload=CalculationContext(
                    calculator_version="v1",
                    input_revision=7,
                    fx_rate_date=date(2026, 5, 5),
                    fx_rate_refs=["fx_rates:2026-05-05:USD:EUR"],
                ).model_dump(mode="python"),
            )
        ],
    )

    result = apply_schema_patch(document, patch)

    assert result.accepted
    assert result.new_document.computed is not None
    assert result.new_document.computed.calculation_context is not None
    assert result.new_document.computed.calculation_context.input_revision == 7
    assert result.new_document.schema_revision == 8
    assert result.new_document.input_revision == 7


def test_forbidden_actor_path_rejects_whole_patch() -> None:
    document = BusinessDocument.empty()
    patch = BusinessSchemaPatch(
        actor=SchemaActor.ROUTER,
        changes=[
            FieldPatch(path="active_profile_name", payload="subscription_recurring"),
            FieldPatch(path="core.founding_capital", payload={"value": 10_000}),
        ],
    )

    result = apply_schema_patch(document, patch)

    assert not result.accepted
    assert result.rejected_reason
    assert result.new_document == document
    assert result.changed_paths == []


def test_direct_revision_patch_is_rejected() -> None:
    document = BusinessDocument.empty()
    patch = BusinessSchemaPatch(
        actor=SchemaActor.SYSTEM,
        changes=[FieldPatch(path="schema_revision", payload=100)],
    )

    result = apply_schema_patch(document, patch)

    assert not result.accepted
    assert result.new_document.schema_revision == 0
