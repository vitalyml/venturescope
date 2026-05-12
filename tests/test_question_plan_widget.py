"""Tests for the question-plan widget's value-extraction helpers.

Locks down the fix for the U1 bug: the widget showed "0 of N answered" even
when fields had been filled because ``_component_numeric_value`` only handled
the legacy nested-Parameter shape (``{"value": {"value": 8.0}}``) and missed
the current flat shape (``{"value": 8.0}``).
"""

from __future__ import annotations

from venturescope.conversation.manager import (
    _aggregate_numeric_value,
    _component_numeric_value,
)


def test_flat_parameter_shape_extracts_value() -> None:
    """Current Parameter shape: ``value`` is the number directly."""
    payload = {
        "value": 8.0,
        "status": "FOUND",
        "source": "USER",
        "confidence": 0.9,
    }
    assert _component_numeric_value(payload) == 8.0


def test_nested_parameter_shape_extracts_value() -> None:
    """Legacy Parameter shape: ``value`` is a NumericFieldValue dict."""
    payload = {
        "value": {"value": 1500.0, "unit": "EUR/month"},
        "status": "FOUND",
    }
    assert _component_numeric_value(payload) == 1500.0


def test_missing_status_returns_none() -> None:
    """Parameters with ``status='MISSING'`` should NOT count as answered."""
    payload = {
        "value": None,
        "status": "MISSING",
    }
    assert _component_numeric_value(payload) is None


def test_value_none_returns_none() -> None:
    assert _component_numeric_value({"value": None, "status": "FOUND"}) is None


def test_non_dict_returns_none() -> None:
    assert _component_numeric_value(None) is None
    assert _component_numeric_value("scalar") is None  # type: ignore[arg-type]


def test_aggregate_walks_path_to_flat_parameter() -> None:
    schema = {
        "revenue_streams": [
            {
                "units_per_month_initial": {
                    "value": 8.0,
                    "status": "FOUND",
                    "source": "USER",
                },
            }
        ],
    }
    assert _aggregate_numeric_value(schema, "revenue_streams[0].units_per_month_initial") == 8.0


def test_aggregate_returns_none_for_missing_param() -> None:
    schema = {
        "core": {
            "opex_salaries_monthly": {"value": None, "status": "MISSING"},
        },
    }
    assert _aggregate_numeric_value(schema, "core.opex_salaries_monthly") is None


def test_aggregate_returns_none_for_missing_path() -> None:
    assert _aggregate_numeric_value({}, "core.opex_salaries_monthly") is None
    assert _aggregate_numeric_value({"core": {}}, "core.opex_salaries_monthly") is None
    assert (
        _aggregate_numeric_value({"revenue_streams": []}, "revenue_streams[0].price_per_unit")
        is None
    )


def test_aggregate_legacy_nested_shape_still_works() -> None:
    """Backwards-compat: legacy nested Parameter shape must still resolve."""
    schema = {
        "core": {
            "opex_salaries_monthly": {
                "value": {"value": 1500.0, "unit": "EUR/month"},
                "status": "FOUND",
            },
        },
    }
    assert _aggregate_numeric_value(schema, "core.opex_salaries_monthly") == 1500.0
