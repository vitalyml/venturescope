from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from venturescope.contracts import (
    BusinessDocument,
    BusinessSchema,
    BusinessSchemaPatch,
    CalculationContext,
    FieldPatch,
    Parameter,
    SchemaActor,
    SourceType,
    apply_schema_patch,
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
