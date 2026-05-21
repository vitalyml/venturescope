from __future__ import annotations

from datetime import date
from enum import Enum

import pytest

from venturescope.contracts.profiles import FieldAcquisition
from venturescope.planner.acquisition import (
    actionable_missing_fields,
    compose_ready_fields,
    is_derived_field,
    merge_component_evidence,
    next_acquisition_task,
)
from venturescope.planner.schema import Attempt, BusinessIdea, FieldEvidence
from venturescope.planner.schema_adapter import empty_schema_for_profile, merge_evidence
from venturescope.schema.base import SourceType


def _idea() -> BusinessIdea:
    return BusinessIdea(
        description="A subscription app",
        location="USA",
        currency="USD",
        today=date(2026, 5, 4),
    )


def _evidence(value: float, unit: str) -> FieldEvidence:
    return FieldEvidence(
        value=value,
        unit=unit,
        source=SourceType.USER,
        confidence="high",
    )


def test_actionable_missing_fields_hide_derived_profile_fields() -> None:
    recipes = {
        "revenue_streams[0].variable_cost_per_unit": FieldAcquisition.model_validate(
            {
                "mode": "component_sum",
                "components": [
                    {
                        "key": "direct_cost",
                        "label": "Direct cost",
                        "question_template": "Direct cost?",
                    }
                ],
            }
        )
    }

    assert is_derived_field("revenue_streams[0].variable_cost_per_unit", recipes)
    assert actionable_missing_fields(
        [
            "revenue_streams[0].price_per_unit",
            "revenue_streams[0].variable_cost_per_unit",
        ],
        recipes,
    ) == ["revenue_streams[0].price_per_unit"]


def test_is_derived_field_respects_direct_mode_and_allow_direct() -> None:
    direct_target = "core.team_size"
    aggregate_target = "core.capex_initial"
    allowed_target = "core.opex_salaries_monthly"
    recipes = {
        direct_target: FieldAcquisition.model_validate({"mode": "direct"}),
        aggregate_target: FieldAcquisition.model_validate(
            {
                "mode": "component_sum",
                "components": [{"key": "equipment", "label": "Equipment"}],
            }
        ),
        allowed_target: FieldAcquisition.model_validate(
            {
                "mode": "component_sum",
                "allow_direct": True,
                "components": [{"key": "payroll", "label": "Payroll"}],
            }
        ),
    }

    assert not is_derived_field(direct_target, recipes)
    assert is_derived_field(aggregate_target, recipes)
    assert not is_derived_field(allowed_target, recipes)


def test_next_acquisition_task_falls_back_from_search_to_component_question() -> None:
    target = "core.capex_initial"
    recipes = {
        target: FieldAcquisition.model_validate(
            {
                "mode": "component_sum",
                "components": [
                    {
                        "key": "equipment",
                        "label": "Equipment",
                        "unit": "money",
                        "source_preference": ["WEB", "USER"],
                        "query_template": "{location} equipment setup cost {currency}",
                        "question_template": "What equipment setup cost should we assume?",
                    }
                ],
            }
        )
    }
    attempts = {
        f"{target}#equipment": [
            Attempt(
                iteration=1,
                action="search",
                target_field=target,
                target_component="equipment",
                query_or_question="q",
                outcome="no_data",
            )
        ]
    }

    task = next_acquisition_task(
        recipes=recipes,
        schema_dict=empty_schema_for_profile({"name": "generic"}),
        attempts=attempts,
        idea=_idea(),
        last_calculation_errors=[f"{target} is required."],
        max_attempts_per_field=2,
    )

    assert task is not None
    assert task.action == "ask_user"
    assert task.target_component == "equipment"
    assert "equipment setup cost" in task.query_or_question.lower()


def test_next_acquisition_task_prioritizes_calculator_error_path() -> None:
    recipes = {
        "core.capex_initial": FieldAcquisition.model_validate(
            {
                "mode": "component_sum",
                "components": [{"key": "equipment", "label": "Equipment"}],
            }
        ),
        "core.opex_salaries_monthly": FieldAcquisition.model_validate(
            {
                "mode": "component_sum",
                "components": [{"key": "payroll", "label": "Payroll"}],
            }
        ),
    }

    task = next_acquisition_task(
        recipes=recipes,
        schema_dict=empty_schema_for_profile({"name": "generic"}),
        attempts={},
        idea=_idea(),
        last_calculation_errors=["missing core.opex_salaries_monthly"],
        max_attempts_per_field=2,
    )

    assert task is not None
    assert task.target_field == "core.opex_salaries_monthly"
    assert task.target_component == "payroll"


def test_component_sum_composes_aggregate_parameter() -> None:
    target = "core.capex_initial"
    recipe = FieldAcquisition.model_validate(
        {
            "mode": "component_sum",
            "output_unit": "money",
            "components": [
                {"key": "equipment", "label": "Equipment", "unit": "money"},
                {"key": "legal", "label": "Legal setup", "unit": "money"},
            ],
        }
    )
    schema = empty_schema_for_profile({"name": "generic"}, currency="USD")

    schema = merge_component_evidence(
        schema,
        target,
        "equipment",
        recipe,
        _evidence(1200.0, "USD"),
        expected_currency="USD",
    )
    schema = merge_component_evidence(
        schema,
        target,
        "legal",
        recipe,
        _evidence(300.0, "USD"),
        expected_currency="USD",
    )

    capex = schema["core"]["capex_initial"]
    assert capex["value"] == pytest.approx(1500.0)
    assert capex["source"] == "CALCULATED"
    assert capex["aggregation"] == "SUM"


def test_component_sum_skips_missing_optional_components() -> None:
    target = "core.capex_initial"
    recipe = FieldAcquisition.model_validate(
        {
            "mode": "component_sum",
            "output_unit": "money",
            "components": [
                {"key": "equipment", "label": "Equipment", "unit": "money"},
                {
                    "key": "contingency",
                    "label": "Contingency",
                    "unit": "money",
                    "optional": True,
                },
            ],
        }
    )
    schema = empty_schema_for_profile({"name": "generic"}, currency="USD")

    schema = merge_component_evidence(
        schema,
        target,
        "equipment",
        recipe,
        _evidence(1200.0, "USD"),
        expected_currency="USD",
    )

    capex = schema["core"]["capex_initial"]
    assert capex["value"] == pytest.approx(1200.0)
    assert [component["key"] for component in capex["components"]] == ["equipment"]


def test_compose_ready_fields_composes_existing_component_payloads() -> None:
    target = "core.capex_initial"
    recipe = FieldAcquisition.model_validate(
        {
            "mode": "component_sum",
            "output_unit": "money",
            "components": [
                {"key": "equipment", "label": "Equipment", "unit": "money"},
            ],
        }
    )
    schema = empty_schema_for_profile({"name": "generic"}, currency="USD")
    schema["core"]["capex_initial"]["components"] = [
        {
            "key": "equipment",
            "label": {"value": "Equipment", "source": "DEFAULT", "confidence": 1.0},
            "value": {
                "value": 1200.0,
                "unit": "USD",
                "source": "USER",
                "confidence": 0.9,
                "status": "FOUND",
            },
            "attributes": {
                "value_kind": {"value": "money", "source": "DEFAULT", "confidence": 1.0}
            },
        }
    ]

    composed = compose_ready_fields(schema, {target: recipe}, expected_currency="USD")

    capex = composed["core"]["capex_initial"]
    assert capex["value"] == pytest.approx(1200.0)
    assert capex["source"] == "CALCULATED"


def test_percent_of_reference_plus_sum_composes_subscription_cost() -> None:
    target = "revenue_streams[0].variable_cost_per_unit"
    recipe = FieldAcquisition.model_validate(
        {
            "mode": "percent_of_reference_plus_sum",
            "reference_path": "revenue_streams[0].price_per_unit",
            "output_unit": "money/subscriber/month",
            "components": [
                {
                    "key": "platform_fee",
                    "label": "Platform fee",
                    "value_kind": "percent",
                    "unit": "percent",
                },
                {
                    "key": "servicing",
                    "label": "Servicing",
                    "unit": "money/subscriber/month",
                },
            ],
        }
    )
    schema = empty_schema_for_profile({"name": "subscription_recurring"}, currency="USD")
    schema = merge_evidence(
        schema,
        "revenue_streams[0].price_per_unit",
        _evidence(20.0, "USD/subscriber/month"),
        expected_currency="USD",
    )

    schema = merge_component_evidence(
        schema,
        target,
        "platform_fee",
        recipe,
        _evidence(30.0, "percent"),
        expected_currency="USD",
    )
    schema = merge_component_evidence(
        schema,
        target,
        "servicing",
        recipe,
        _evidence(2.0, "USD/subscriber/month"),
        expected_currency="USD",
    )

    variable_cost = schema["revenue_streams"][0]["variable_cost_per_unit"]
    assert variable_cost["value"] == pytest.approx(8.0)
    assert variable_cost["currency"] == "USD"


def test_percent_component_value_one_means_one_percent() -> None:
    target = "revenue_streams[0].variable_cost_per_unit"
    recipe = FieldAcquisition.model_validate(
        {
            "mode": "percent_of_reference_plus_sum",
            "reference_path": "revenue_streams[0].price_per_unit",
            "output_unit": "money/subscriber/month",
            "components": [
                {
                    "key": "platform_fee",
                    "label": "Platform fee",
                    "value_kind": "percent",
                    "unit": "percent",
                }
            ],
        }
    )
    schema = empty_schema_for_profile({"name": "subscription_recurring"}, currency="USD")
    schema = merge_evidence(
        schema,
        "revenue_streams[0].price_per_unit",
        _evidence(100.0, "USD/subscriber/month"),
        expected_currency="USD",
    )

    schema = merge_component_evidence(
        schema,
        target,
        "platform_fee",
        recipe,
        _evidence(1.0, "percent"),
        expected_currency="USD",
    )

    variable_cost = schema["revenue_streams"][0]["variable_cost_per_unit"]
    assert variable_cost["value"] == pytest.approx(1.0)


def test_weighted_average_composes_cac() -> None:
    target = "customer_dynamics.acquisition_cost_per_customer"
    recipe = FieldAcquisition.model_validate(
        {
            "mode": "weighted_average",
            "output_unit": "money/customer",
            "components": [
                {"key": "paid_social", "label": "Paid social CAC", "weight": 0.75},
                {"key": "search", "label": "Search CAC", "weight": 0.25},
            ],
        }
    )
    schema = empty_schema_for_profile({"name": "subscription_recurring"}, currency="USD")

    schema = merge_component_evidence(
        schema,
        target,
        "paid_social",
        recipe,
        _evidence(40.0, "USD/customer"),
        expected_currency="USD",
    )
    schema = merge_component_evidence(
        schema,
        target,
        "search",
        recipe,
        _evidence(20.0, "USD/customer"),
        expected_currency="USD",
    )

    cac = schema["customer_dynamics"]["acquisition_cost_per_customer"]
    assert cac["value"] == pytest.approx(35.0)
    assert cac["aggregation"] == "WEIGHTED_AVERAGE"


class _StaleSourceType(str, Enum):
    """Parallel ``SourceType`` class for hot-reload simulation tests."""

    USER = "USER"
    DOCUMENT = "DOCUMENT"
    WEB = "WEB"
    DEFAULT = "DEFAULT"
    CALCULATED = "CALCULATED"


def test_merge_component_evidence_handles_stale_source_enum_identity() -> None:
    # Regression: after Streamlit/Jupyter hot-reload, ``evidence.source`` may
    # be an instance of a previous ``SourceType`` class object while the
    # imported ``SourceType`` is fresh. The old code path used
    # ``isinstance(source, SourceType)`` and fell back to ``str(source)`` →
    # ``"SourceType.WEB"`` (Python 3.11+ str-Enum repr), which then failed
    # Pydantic enum validation downstream and surfaced as
    # ``merge error: ... Input should be 'USER', 'DOCUMENT', 'WEB', ...``.
    target = "core.capex_initial"
    recipe = FieldAcquisition.model_validate(
        {
            "mode": "component_sum",
            "output_unit": "money",
            "components": [
                {"key": "equipment", "label": "Equipment", "unit": "money"},
            ],
        }
    )
    schema = empty_schema_for_profile({"name": "generic"}, currency="USD")
    # ``model_construct`` skips Pydantic validation so we can attach an enum
    # value whose class identity differs from the imported ``SourceType``.
    stale_evidence = FieldEvidence.model_construct(
        value=1200.0,
        unit="USD",
        source=_StaleSourceType.WEB,  # type: ignore[arg-type]
        confidence="high",
    )

    schema = merge_component_evidence(
        schema,
        target,
        "equipment",
        recipe,
        stale_evidence,
        expected_currency="USD",
        source_urls=["https://example.com/cost"],
    )

    component = schema["core"]["capex_initial"]["components"][0]
    assert component["value"]["source"] == "WEB"
