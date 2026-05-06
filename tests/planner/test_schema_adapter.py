from __future__ import annotations

from typing import Any

import pytest

from venturescope.planner.schema import FieldEvidence
from venturescope.planner.schema_adapter import (
    _WEB_LEAF_TOKENS,
    empty_schema_for_profile,
    field_source,
    iter_schema_leaves,
    merge_evidence,
)
from venturescope.schema.base import SourceType
from venturescope.schema.business import BusinessSchema


def _profile(name: str = "subscription_recurring") -> dict[str, Any]:
    return {"name": name}


def test_iter_schema_leaves_yields_known_business_paths() -> None:
    schema = empty_schema_for_profile(_profile())
    paths = {path for path, _leaf in iter_schema_leaves(schema)}

    expected_subset = {
        "core.founding_capital",
        "core.team_size",
        "core.capex_initial",
        "core.opex_salaries_monthly",
        "core.opex_rent_utilities_monthly",
        "revenue_streams[0].price_per_unit",
        "revenue_streams[0].units_per_month_initial",
        "revenue_streams[0].variable_cost_per_unit",
        "customer_dynamics.acquisition_cost_per_customer",
        "customer_dynamics.monthly_churn_rate",
    }
    assert expected_subset.issubset(paths)

    for _path, leaf in iter_schema_leaves(schema):
        assert isinstance(leaf, dict)
        assert "value" in leaf
        assert "status" in leaf


def test_merge_evidence_is_idempotent_and_validates() -> None:
    schema = empty_schema_for_profile(_profile())
    target = "revenue_streams[0].price_per_unit"
    evidence = FieldEvidence(
        value=49.0,
        unit="USD/month",
        source=SourceType.USER,
        confidence="high",
    )

    once = merge_evidence(schema, target, evidence)
    twice = merge_evidence(once, target, evidence)

    leaf_once = once["revenue_streams"][0]["price_per_unit"]
    leaf_twice = twice["revenue_streams"][0]["price_per_unit"]
    assert leaf_once == leaf_twice
    assert leaf_once["value"] == pytest.approx(49.0)
    assert leaf_once["status"] == "FOUND"
    assert leaf_once["unit"] == "USD/month"
    assert leaf_once["confidence"] == pytest.approx(0.9)
    assert once["schema_revision"] == 2
    assert once["input_revision"] == 2
    assert twice["schema_revision"] == 3
    assert twice["input_revision"] == 3

    BusinessSchema.model_validate(twice)


def test_merge_evidence_supports_textual_fields() -> None:
    schema = empty_schema_for_profile(_profile("transactional_retail"))
    target = "core.region"
    evidence = FieldEvidence(
        value="Near Champs-Élysées, Paris",
        source=SourceType.USER,
        confidence="high",
        note="from user",
    )

    merged = merge_evidence(schema, target, evidence)

    leaf = merged["core"]["region"]
    assert leaf["value"] == "Near Champs-Élysées, Paris"
    assert leaf["unit"] is None
    assert leaf["status"] == "FOUND"

    BusinessSchema.model_validate(merged)


def test_empty_schema_for_profile_populates_first_revenue_stream() -> None:
    schema = empty_schema_for_profile(_profile("transactional_retail"))
    assert schema["domain_profile_name"] == "transactional_retail"
    assert schema["active_profile_name"] == "transactional_retail"
    assert schema["schema_revision"] == 1
    assert schema["input_revision"] == 1
    assert isinstance(schema["revenue_streams"], list)
    assert len(schema["revenue_streams"]) >= 1
    first_stream = schema["revenue_streams"][0]
    assert "price_per_unit" in first_stream
    assert first_stream["price_per_unit"]["status"] == "MISSING"

    no_profile = empty_schema_for_profile({})
    assert no_profile["domain_profile_name"] is None
    assert no_profile["active_profile_name"] is None
    assert no_profile["schema_revision"] == 0
    assert no_profile["input_revision"] == 0
    assert no_profile["revenue_streams"][0]["price_per_unit"]["status"] == "MISSING"


def test_field_source_classification_matches_documented_rules() -> None:
    assert field_source("core.founding_capital") == "either"
    assert field_source("core.capex_initial") == "either"
    assert field_source("core.opex_salaries_monthly") == "either"
    assert field_source("core.opex_rent_utilities_monthly") == "either"

    for token in _WEB_LEAF_TOKENS:
        assert field_source(f"revenue_streams[0].{token}") == "web", token
    assert field_source("customer_dynamics.acquisition_cost_per_customer") == "web"

    assert field_source("customer_dynamics.monthly_churn_rate") == "user"
    assert field_source("core.team_size") == "user"
    assert field_source("core.cash_gap_days") == "user"
