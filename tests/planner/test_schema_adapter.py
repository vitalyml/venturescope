from __future__ import annotations

from typing import Any

import pytest

from venturescope.contracts.field_docs import ContributingSource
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
    assert leaf_once["confidence"] == "high"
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


def test_merge_evidence_populates_source_refs_for_web() -> None:
    """ADR-0005 §A: web evidence carries the full grounding URL list."""
    schema = empty_schema_for_profile(_profile())
    target = "customer_dynamics.acquisition_cost_per_customer"
    evidence = FieldEvidence(
        value=125.0,
        unit="EUR/customer",
        source=SourceType.WEB,
        source_url="https://primary-source.example.com/cac",
        confidence="medium",
    )
    extra_urls = [
        "https://primary-source.example.com/cac",  # dedup with source_url
        "https://benchmark-report.example.com/saas-cee",
        "https://industry-data.example.com/eastern-europe",
    ]

    merged = merge_evidence(schema, target, evidence, source_urls=extra_urls)
    leaf = merged["customer_dynamics"]["acquisition_cost_per_customer"]
    assert leaf["source_ref"] == "https://primary-source.example.com/cac"
    assert leaf["source_refs"] == [
        "https://primary-source.example.com/cac",
        "https://benchmark-report.example.com/saas-cee",
        "https://industry-data.example.com/eastern-europe",
    ]


def test_merge_evidence_cleaned_urls_override_observer_source_url() -> None:
    """If observer echoes the synthesis URL but caller supplies a cleaned
    list, the cleaned list wins (both for source_refs and the canonical
    source_ref). The synthesis placeholder must never become a primary
    source.
    """
    schema = empty_schema_for_profile(_profile())
    target = "customer_dynamics.acquisition_cost_per_customer"
    evidence = FieldEvidence(
        value=125.0,
        unit="EUR/customer",
        source=SourceType.WEB,
        # Observer ECHOES the synthesis placeholder here:
        source_url="https://gemini.google.com/",
        confidence="medium",
    )
    cleaned_urls = [
        "https://benchmark-report.example.com/saas-cee",
        "https://industry-data.example.com/eastern-europe",
    ]
    merged = merge_evidence(schema, target, evidence, source_urls=cleaned_urls)
    leaf = merged["customer_dynamics"]["acquisition_cost_per_customer"]
    # Primary ref comes from the cleaned list, NOT the synthesis placeholder.
    assert leaf["source_ref"] == "https://benchmark-report.example.com/saas-cee"
    assert leaf["source_refs"] == cleaned_urls
    assert "gemini.google.com" not in leaf["source_ref"]


def test_merge_evidence_empty_url_list_blocks_synthesis_fallback() -> None:
    """An explicitly-empty source_urls list means 'no real URL available' —
    must NOT fall back to evidence.source_url even if the observer set one."""
    schema = empty_schema_for_profile(_profile())
    target = "customer_dynamics.acquisition_cost_per_customer"
    evidence = FieldEvidence(
        value=125.0,
        unit="EUR/customer",
        source=SourceType.WEB,
        source_url="https://gemini.google.com/",  # synthesis placeholder
        confidence="medium",
    )
    merged = merge_evidence(schema, target, evidence, source_urls=[])
    leaf = merged["customer_dynamics"]["acquisition_cost_per_customer"]
    assert leaf["source_ref"] is None
    assert leaf["source_refs"] == []


def test_merge_evidence_user_source_has_empty_source_refs() -> None:
    """User-sourced values do not carry web grounding URLs."""
    schema = empty_schema_for_profile(_profile())
    target = "revenue_streams[0].price_per_unit"
    evidence = FieldEvidence(
        value=49.0,
        unit="EUR/month",
        source=SourceType.USER,
        confidence="high",
    )
    merged = merge_evidence(
        schema,
        target,
        evidence,
        source_urls=["https://should-be-ignored.example.com/"],
    )
    leaf = merged["revenue_streams"][0]["price_per_unit"]
    assert leaf["source_ref"] == "planner:user_answer"
    assert leaf["source_refs"] == []


def test_merge_evidence_averaged_writes_components_with_contributing_sources() -> None:
    """Усреднённое значение из ≥2 источников раскладывается в ``components`` с
    ``aggregation=AVERAGE`` — основа для UI-блока «как получено»."""
    schema = empty_schema_for_profile(_profile())
    target = "customer_dynamics.acquisition_cost_per_customer"
    evidence = FieldEvidence(
        value=180.0,
        unit="EUR/customer",
        source=SourceType.WEB,
        source_url="https://stripe.example.com/cac",
        confidence="medium",
        aggregation="average",
        averaged_from_count=3,
        contributing_sources=[
            ContributingSource(
                url="https://stripe.example.com/cac",
                domain="stripe.example.com",
                value=140.0,
                unit="EUR/customer",
                excerpt="median paid CAC 140 EUR",
                weight=1.0,
            ),
            ContributingSource(
                url="https://baremetrics.example.com/cac",
                domain="baremetrics.example.com",
                value=180.0,
                unit="EUR/customer",
                excerpt=None,
                weight=1.0,
            ),
            ContributingSource(
                url="https://profitwell.example.com/cac",
                domain="profitwell.example.com",
                value=220.0,
                unit="EUR/customer",
                excerpt=None,
                weight=1.0,
            ),
        ],
    )

    merged = merge_evidence(
        schema,
        target,
        evidence,
        source_urls=[cs.url for cs in evidence.contributing_sources],
    )
    leaf = merged["customer_dynamics"]["acquisition_cost_per_customer"]
    assert leaf["aggregation"] == "AVERAGE"
    # ``components_aggregation_valid`` сбрасывается патч-нормализатором, см.
    # _reset_stale_components_aggregation_validity в contracts/patches.py.
    assert leaf["components_aggregation_valid"] is None
    assert [c["key"] for c in leaf["components"]] == [
        "stripe.example.com",
        "baremetrics.example.com",
        "profitwell.example.com",
    ]
    values = [c["value"]["value"] for c in leaf["components"]]
    assert values == [140.0, 180.0, 220.0]
    urls = [c["value"]["source_ref"] for c in leaf["components"]]
    assert urls == [
        "https://stripe.example.com/cac",
        "https://baremetrics.example.com/cac",
        "https://profitwell.example.com/cac",
    ]
    assert leaf["components"][0]["notes"] == "median paid CAC 140 EUR"

    # Round-trips through the full schema validator.
    BusinessSchema.model_validate(merged)


def test_merge_evidence_single_source_does_not_write_components() -> None:
    """Не-усреднённое значение оставляет ``components`` пустым — раскладывать
    нечего, UI просто не покажет экспандер."""
    schema = empty_schema_for_profile(_profile())
    target = "customer_dynamics.acquisition_cost_per_customer"
    evidence = FieldEvidence(
        value=200.0,
        unit="EUR/customer",
        source=SourceType.WEB,
        source_url="https://only-one.example.com/cac",
        confidence="medium",
        aggregation="single",
    )

    merged = merge_evidence(schema, target, evidence)
    leaf = merged["customer_dynamics"]["acquisition_cost_per_customer"]
    assert leaf["components"] == []
    assert leaf["aggregation"] is None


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
