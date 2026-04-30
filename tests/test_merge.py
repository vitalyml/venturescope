"""Tests for deterministic deep_merge semantics."""

from __future__ import annotations

import pytest

from venturescope.extraction.merge import deep_merge
from venturescope.schema.business import BusinessSchema


def _empty_prior() -> dict:
    return BusinessSchema.empty().model_dump()


def test_merge_with_empty_partial_returns_prior_shape() -> None:
    prior = _empty_prior()
    merged = deep_merge(prior, {})
    assert "core" in merged
    assert merged["core"]["region"]["value"] is None


def test_partial_parameter_value_wins_over_prior_none() -> None:
    prior = _empty_prior()
    partial = {"core": {"team_size": {"value": 5, "source": "USER"}}}

    merged = deep_merge(prior, partial)

    assert merged["core"]["team_size"]["value"] == 5
    assert merged["core"]["team_size"]["source"] == "USER"
    assert merged["core"]["team_size"]["status"] == "MISSING"


def test_partial_null_does_not_erase_prior_value() -> None:
    prior = _empty_prior()
    prior["core"]["team_size"]["value"] = 10
    prior["core"]["team_size"]["source"] = "USER"

    partial = {"core": {"team_size": {"value": None, "source": None}}}
    merged = deep_merge(prior, partial)

    assert merged["core"]["team_size"]["value"] == 10
    assert merged["core"]["team_size"]["source"] == "USER"


def test_partial_non_null_overwrites_prior_non_null() -> None:
    prior = _empty_prior()
    prior["core"]["team_size"]["value"] = 3

    partial = {"core": {"team_size": {"value": 7}}}
    merged = deep_merge(prior, partial)

    assert merged["core"]["team_size"]["value"] == 7


def test_revenue_streams_list_of_dicts_merges_index_wise() -> None:
    prior = _empty_prior()
    prior["revenue_streams"][0]["name"] = "base"
    prior["revenue_streams"][0]["price_per_unit"]["value"] = 100

    partial = {
        "revenue_streams": [
            {"price_per_unit": {"value": 150}},
            {"name": "second", "unit_name": "widget"},
        ]
    }
    merged = deep_merge(prior, partial)

    assert len(merged["revenue_streams"]) == 2
    assert merged["revenue_streams"][0]["name"] == "base"
    assert merged["revenue_streams"][0]["price_per_unit"]["value"] == 150
    assert merged["revenue_streams"][1]["name"] == "second"
    assert merged["revenue_streams"][1]["unit_name"] == "widget"


def test_list_elements_are_not_appended_or_concatenated() -> None:
    prior = {"revenue_streams": [{"name": "a"}, {"name": "b"}]}
    partial = {"revenue_streams": [{"name": "A"}]}

    merged = deep_merge(prior, partial)

    assert [item["name"] for item in merged["revenue_streams"]] == ["A", "b"]


def test_unknown_top_level_key_raises_value_error() -> None:
    prior = _empty_prior()
    with pytest.raises(ValueError):
        deep_merge(prior, {"bogus_field": {"value": 1}})


def test_computed_is_never_touched() -> None:
    prior = _empty_prior()
    prior["computed"] = {"existing": "sentinel"}

    partial = {"computed": {"existing": "mutated"}}
    merged = deep_merge(prior, partial)

    assert merged["computed"] == {"existing": "sentinel"}


def test_revenue_streams_index_wise_merge_preserves_fields_and_length() -> None:
    prior = _empty_prior()
    prior["revenue_streams"][0]["price_per_unit"]["value"] = 50

    partial = {
        "revenue_streams": [
            {"units_per_month_initial": {"value": 120, "source": "USER"}},
        ]
    }
    merged = deep_merge(prior, partial)

    assert len(merged["revenue_streams"]) == 1
    assert merged["revenue_streams"][0]["price_per_unit"]["value"] == 50
    assert merged["revenue_streams"][0]["units_per_month_initial"]["value"] == 120


def test_scalar_list_replaced_only_when_partial_non_null() -> None:
    prior = {"core": {"region": {"value": ["US", "CA"]}}}
    partial_none = {"core": {"region": {"value": None}}}

    merged_none = deep_merge(prior, partial_none)
    assert merged_none["core"]["region"]["value"] == ["US", "CA"]

    partial_replace = {"core": {"region": {"value": ["EU"]}}}
    merged_replace = deep_merge(prior, partial_replace)
    assert merged_replace["core"]["region"]["value"] == ["EU"]


def test_scalar_list_empty_partial_replaces_wholesale() -> None:
    prior = {"core": {"region": {"value": ["US", "CA"]}}}
    partial: dict = {"core": {"region": {"value": []}}}

    merged = deep_merge(prior, partial)

    assert merged["core"]["region"]["value"] == []


def test_status_and_source_propagate_on_parameter_merge() -> None:
    prior = _empty_prior()
    partial = {
        "core": {
            "team_size": {
                "value": 6,
                "source": "USER",
                "status": "PROVIDED",
                "confidence": 0.9,
            }
        }
    }
    merged = deep_merge(prior, partial)

    assert merged["core"]["team_size"]["value"] == 6
    assert merged["core"]["team_size"]["source"] == "USER"
    assert merged["core"]["team_size"]["status"] == "PROVIDED"
    assert merged["core"]["team_size"]["confidence"] == 0.9


def test_missing_partial_slots_treated_as_empty_dict() -> None:
    prior = {"revenue_streams": [{"name": "a"}, {"name": "b"}]}
    partial = {"revenue_streams": [{"unit_name": "u"}]}

    merged = deep_merge(prior, partial)

    assert merged["revenue_streams"][0]["name"] == "a"
    assert merged["revenue_streams"][0]["unit_name"] == "u"
    assert merged["revenue_streams"][1]["name"] == "b"


def test_non_dict_top_level_raises_type_error() -> None:
    with pytest.raises(TypeError):
        deep_merge([], {})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        deep_merge({}, [])  # type: ignore[arg-type]
