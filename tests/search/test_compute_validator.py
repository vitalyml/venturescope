"""Tests for the runtime validator inside ``search.agent._execute_compute``.

The validator rejects compute calls whose ``variables`` dict contains values
that did not come from a prior ``search_sub_metric`` result in the same turn.
This prevents the failure mode where the LLM fabricates round numbers (e.g.
``backend_cost=100000, admin_cost=100000``) into ``variables`` without
searching for them, then claims the fabricated sum as a grounded estimate.
"""

from __future__ import annotations

from typing import Any

from venturescope.search.agent import (
    _collect_prior_search_values,
    _execute_compute,
    _value_matches_prior,
)


def _search_obs(value: float | None) -> dict[str, Any]:
    """Build a minimal observation matching what the agent loop records."""
    return {"tool": "search_sub_metric", "args": {}, "obs": {"value": value}}


def test_collect_prior_search_values_skips_nulls_and_other_tools() -> None:
    observations: list[dict[str, Any]] = [
        _search_obs(50000.0),
        _search_obs(None),
        {"tool": "compute", "args": {}, "obs": {"result": 99}},
        _search_obs(1200.5),
    ]
    assert _collect_prior_search_values(observations) == [50000.0, 1200.5]


def test_value_matches_prior_uses_float_tolerance() -> None:
    # Within 1% — should match.
    assert _value_matches_prior(50000.0, [50001.0]) == 0
    # Well within tolerance for small numbers via the absolute floor of 1.0.
    assert _value_matches_prior(0.5, [0.495]) == 0
    # Outside tolerance — no match.
    assert _value_matches_prior(50000.0, [51000.0]) is None


def test_compute_accepts_grounded_variables() -> None:
    observations = [_search_obs(50000.0), _search_obs(1200.0)]
    out = _execute_compute(
        {"formula": "dev + tools", "variables": {"dev": 50000.0, "tools": 1200.0}},
        prior_observations=observations,
    )
    assert "error" not in out
    assert out["result"] == 51200.0


def test_compute_rejects_fabricated_variable() -> None:
    """The 600K capex bug repro: one search returned 50000, LLM tries to add
    two fabricated 100000 components on top — validator must deny."""
    observations = [_search_obs(50000.0)]
    out = _execute_compute(
        {
            "formula": "dev + backend + admin",
            "variables": {"dev": 50000.0, "backend": 100000.0, "admin": 100000.0},
        },
        prior_observations=observations,
    )
    assert "error" in out
    assert "backend=100000" in out["error"]
    assert "admin=100000" in out["error"]
    assert "50000" in out["error"]  # mentions available values


def test_compute_does_not_reuse_one_search_for_multiple_variables() -> None:
    """One search result can ground at most one variable — otherwise the LLM
    could plug the same 50K into ``backend`` and ``admin`` and claim both."""
    observations = [_search_obs(50000.0)]
    out = _execute_compute(
        {"formula": "backend + admin", "variables": {"backend": 50000.0, "admin": 50000.0}},
        prior_observations=observations,
    )
    assert "error" in out
    # First match consumed by ``backend``; ``admin`` should be reported missing.
    assert "admin=50000" in out["error"]


def test_compute_without_prior_observations_runs_legacy() -> None:
    """When ``prior_observations`` is None (legacy callsites), guard is skipped."""
    out = _execute_compute(
        {"formula": "a + b", "variables": {"a": 1.0, "b": 2.0}},
        prior_observations=None,
    )
    assert "error" not in out
    assert out["result"] == 3.0


def test_compute_rejects_div12_for_monthly_target() -> None:
    """The avg_salary_monthly bug repro: agent searched for "annual salary",
    map already converted to monthly, agent's compute divides by 12 again →
    double-conversion, value off by 12×. Validator must deny."""
    observations = [_search_obs(1013.33)]
    out = _execute_compute(
        {"formula": "annual_salary / 12", "variables": {"annual_salary": 1013.33}},
        prior_observations=observations,
        target_field="core.avg_salary_monthly",
    )
    assert "error" in out
    assert "/ 12" in out["error"]
    assert "monthly" in out["error"]


def test_compute_allows_div12_for_non_monthly_target() -> None:
    """The guard fires only for ``_monthly`` targets — other fields may
    legitimately divide by 12 (e.g. annual revenue → monthly average)."""
    observations = [_search_obs(60000.0)]
    out = _execute_compute(
        {"formula": "annual_rev / 12", "variables": {"annual_rev": 60000.0}},
        prior_observations=observations,
        target_field="customer_dynamics.monthly_churn_rate",
    )
    assert "error" not in out
    assert out["result"] == 5000.0


def test_compute_div12_guard_matches_no_space_form() -> None:
    """The guard matches ``/12``, ``/ 12``, and ``/12.0`` — the LLM may
    write any of those equivalently."""
    observations = [_search_obs(1200.0)]
    out_no_space = _execute_compute(
        {"formula": "x/12", "variables": {"x": 1200.0}},
        prior_observations=observations,
        target_field="core.opex_salaries_monthly",
    )
    assert "error" in out_no_space

    out_decimal = _execute_compute(
        {"formula": "x / 12.0", "variables": {"x": 1200.0}},
        prior_observations=observations,
        target_field="core.opex_salaries_monthly",
    )
    assert "error" in out_decimal
