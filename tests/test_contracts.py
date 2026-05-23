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
    CalculatorRunStatus,
    FieldPatch,
    Formula,
    FormulaComponent,
    Parameter,
    ParameterAggregation,
    ParameterComponent,
    ParameterStatus,
    SchemaActor,
    SourceType,
    SubscriptionRecurringComputed,
    SubscriptionRecurringInputUsed,
    SubscriptionRecurringMonteCarloSummary,
    SubscriptionRecurringMonthlyRow,
    SubscriptionRecurringTornadoRow,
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
        confidence="high",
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
        Parameter(confidence=1.5)  # type: ignore[arg-type]  # умышленно невалидный float


def test_parameter_statuses_include_unavailable_and_not_applicable() -> None:
    assert Parameter(status=ParameterStatus.UNAVAILABLE).status == ParameterStatus.UNAVAILABLE
    assert Parameter(status=ParameterStatus.NOT_APPLICABLE).status == ParameterStatus.NOT_APPLICABLE


def test_parameter_can_store_one_level_components() -> None:
    parameter = Parameter[float](
        value=54_000,
        unit="money",
        currency="EUR",
        source=SourceType.CALCULATED,
        confidence="medium",
        aggregation=ParameterAggregation.SUM,
        components_aggregation_valid=True,
        components=[
            ParameterComponent(
                key="renovation",
                label=AtomicParameter[str](
                    value="Renovation",
                    source=SourceType.USER,
                    confidence="high",
                ),
                value=AtomicParameter[float](
                    value=30_000,
                    unit="money",
                    currency="EUR",
                    source=SourceType.USER,
                    confidence="high",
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
                    confidence="medium",
                ),
                attributes={
                    "vendor": AtomicParameter[str | int | float | bool](
                        value="La Marzocco",
                        source=SourceType.WEB,
                        confidence="medium",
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


def test_atomic_parameter_can_carry_level_2_formula() -> None:
    """ADR-0006: direct-поле, посчитанное search-агентом через ``compute``,
    сохраняет формулу + переменные с источниками."""
    parameter = Parameter[float](
        value=2000.0,
        unit="EUR/month",
        currency="EUR",
        source=SourceType.WEB,
        confidence="medium",
        formula=Formula(
            expression="area_sqm * price_per_sqm",
            components=[
                FormulaComponent(
                    label="area_sqm",
                    value=80.0,
                    unit="m^2",
                    source_url="https://example-coworking.de/berlin",
                    confidence="high",
                ),
                FormulaComponent(
                    label="price_per_sqm",
                    value=25.0,
                    unit="EUR/m^2/month",
                    source_url="https://example-realty.de/berlin",
                    source_refs=["https://example-realty.de/berlin"],
                    confidence="medium",
                    note="office grade B, Mitte",
                ),
            ],
        ),
    )

    assert parameter.formula is not None
    assert parameter.formula.expression == "area_sqm * price_per_sqm"
    assert parameter.formula.components[0].value == 80.0
    assert parameter.formula.components[1].confidence == "medium"
    dumped = parameter.model_dump(mode="json")
    assert dumped["formula"]["components"][1]["note"] == "office grade B, Mitte"


def test_parameter_rejects_both_formula_and_components() -> None:
    """ADR-0006 §C: validator запрещает одновременное наличие Level-1 SUM-разбивки
    и Level-2 формулы — это два разных способа собрать число."""
    with pytest.raises(ValidationError, match="formula"):
        Parameter[float](
            value=2000.0,
            aggregation=ParameterAggregation.SUM,
            components=[
                ParameterComponent(
                    key="x",
                    value=AtomicParameter[float](value=2000.0, unit="EUR", source=SourceType.USER),
                )
            ],
            formula=Formula(expression="x", components=[FormulaComponent(label="x", value=2000.0)]),
        )


def test_parameter_rejects_formula_with_aggregation_only() -> None:
    """Aggregation без components всё равно считается Level-1 веткой —
    нельзя совмещать с Level-2 формулой."""
    with pytest.raises(ValidationError, match="formula"):
        Parameter[float](
            value=2000.0,
            aggregation=ParameterAggregation.SUM,
            formula=Formula(expression="x", components=[FormulaComponent(label="x", value=2000.0)]),
        )


def test_parameter_formula_alone_is_valid() -> None:
    """Direct-поле с формулой и без components — валидно (rent case)."""
    parameter = Parameter[float](
        value=2000.0,
        unit="EUR/month",
        formula=Formula(expression="x", components=[FormulaComponent(label="x", value=2000.0)]),
    )
    assert parameter.formula is not None
    assert parameter.components == []
    assert parameter.aggregation is None


def test_parameter_components_without_formula_is_valid() -> None:
    """Level-1 SUM без Level-2 формулы — текущее поведение, не сломалось."""
    parameter = Parameter[float](
        value=100.0,
        aggregation=ParameterAggregation.SUM,
        components=[
            ParameterComponent(
                key="x", value=AtomicParameter[float](value=100.0, source=SourceType.USER)
            )
        ],
    )
    assert parameter.formula is None


def test_component_value_can_carry_level_2_formula() -> None:
    """ADR-0006: Level-2 формула живёт на ``AtomicParameter`` (база),
    поэтому ``ParameterComponent.value`` (AtomicParameter[float]) тоже получает её."""
    component = ParameterComponent(
        key="equipment",
        value=AtomicParameter[float](
            value=4500.0,
            unit="EUR",
            source=SourceType.CALCULATED,
            formula=Formula(
                expression="price_per_laptop * team_size",
                components=[
                    FormulaComponent(label="price_per_laptop", value=1500.0, unit="EUR"),
                    FormulaComponent(label="team_size", value=3, unit="people"),
                ],
            ),
        ),
    )
    assert component.value.formula is not None
    assert component.value.formula.components[0].value == 1500.0


def test_atomic_parameter_formula_defaults_to_none() -> None:
    """Existing snapshots без ``formula`` остаются валидными — Pydantic ставит ``None``."""
    atom = AtomicParameter[float](value=10.0, source=SourceType.USER)
    assert atom.formula is None
    assert "formula" in atom.model_dump()
    assert atom.model_dump()["formula"] is None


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
    # Контракт хранит метку: float 0.8 пробросился через _coerce_confidence_label.
    assert capex.components[0].value.confidence == "high"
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
    # Возвращает метку: floats бакетируются по тем же порогам, что и в Pydantic-
    # валидаторе (high≥0.75, medium≥0.45, иначе low). 0.70 ниже 0.75 → medium.
    assert combine_confidences([0.95, 0.70, None, 0.80]) == "medium"
    assert combine_confidences([None, None]) is None
    assert combine_confidences(["high", "high", "low"]) == "low"
    assert combine_confidences(["high", "medium"]) == "medium"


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


def test_subscription_recurring_computed_models_store_bounded_result() -> None:
    computed = SubscriptionRecurringComputed(
        status=CalculatorRunStatus.SUCCESS,
        calculation_context=CalculationContext(
            calculator_version="subscription_recurring:v1",
            input_revision=3,
            projection_months=12,
            monte_carlo_runs=1000,
            random_seed=42,
        ),
        inputs_used=[
            SubscriptionRecurringInputUsed(
                path="revenue_streams[0].price_per_unit",
                value=49.0,
                unit="money/month",
                currency="USD",
                source="USER",
                confidence="high",
                status="FOUND",
                has_components=False,
                range_source=UncertaintyRangeSource.CONFIDENCE_POLICY,
            )
        ],
        monthly_rows=[
            SubscriptionRecurringMonthlyRow(
                month=1,
                subscribers_start=100.0,
                new_paid=20.0,
                new_organic=5.0,
                churned=4.0,
                net_adds=21.0,
                subscribers_end=121.0,
                mrr_end=5929.0,
                recognized_revenue=5414.5,
                variable_cost=1082.9,
                fixed_opex=3000.0,
                total_cost=4082.9,
                tax=0.0,
                net_cash_flow=1331.6,
                cash_balance=101331.6,
                burn_multiple=None,
            )
        ],
        tornado=[
            SubscriptionRecurringTornadoRow(
                input_path="customer_dynamics.monthly_churn_rate",
                metric_name="ending_cash",
                base_value=101331.6,
                low_input_value=0.03,
                high_input_value=0.07,
                low_metric_value=110000.0,
                high_metric_value=90000.0,
                delta_abs=20000.0,
                range_source=UncertaintyRangeSource.CONFIDENCE_POLICY,
            )
        ],
        monte_carlo=SubscriptionRecurringMonteCarloSummary(
            runs=1000,
            random_seed=42,
            probability_cashout_within_projection=0.12,
            probability_cashout_before_target=None,
            target_runway_months=None,
        ),
    )

    assert computed.summary.ltv.status == ParameterStatus.MISSING
    assert computed.calculation_context is not None
    assert computed.monthly_rows[0].cash_balance == 101331.6
    assert computed.tornado[0].range_source == UncertaintyRangeSource.CONFIDENCE_POLICY
    assert computed.monte_carlo is not None
    assert computed.monte_carlo.runs == 1000


def test_calculator_patch_can_store_subscription_recurring_computed_result() -> None:
    document = BusinessDocument.empty()
    document.input_revision = 3
    document.schema_revision = 3
    patch = BusinessSchemaPatch(
        actor=SchemaActor.CALCULATOR,
        changes=[
            FieldPatch(
                path="computed.subscription_recurring",
                payload=SubscriptionRecurringComputed(
                    status=CalculatorRunStatus.BLOCKED,
                    calculation_context=CalculationContext(
                        calculator_version="subscription_recurring:v1",
                        input_revision=3,
                        projection_months=12,
                    ),
                    errors=["Missing required input: core.founding_capital"],
                ).model_dump(mode="python"),
            )
        ],
    )

    result = apply_schema_patch(document, patch)

    assert result.accepted
    assert result.new_document.computed is not None
    assert result.new_document.computed.subscription_recurring is not None
    assert result.new_document.computed.subscription_recurring.status == CalculatorRunStatus.BLOCKED
    assert result.new_document.computed.subscription_recurring.errors == [
        "Missing required input: core.founding_capital"
    ]
    assert result.new_document.schema_revision == 4
    assert result.new_document.input_revision == 3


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
