"""Минимальный smoke для детерминированного goal-seek (см. docs/lever-advisor)."""

from __future__ import annotations

from test_subscription_recurring_calculator import _document

from venturescope.calculators.goal_seek import evaluate, goal_seek, list_levers

_PM = 24


def test_list_levers_matches_tornado_set() -> None:
    levers = {lever.path for lever in list_levers(_document(), projection_months=_PM)}
    assert "revenue_streams[0].price_per_unit" in levers
    assert "customer_dynamics.acquisition_cost_per_customer" in levers
    # founding_capital / marketing — управленческие, в наборе их нет.
    assert "core.founding_capital" not in levers
    assert "core.opex_marketing_monthly" not in levers


def test_goal_seek_finds_reachable_threshold() -> None:
    doc = _document()
    # База LTV:CAC = 8; цель >= 12 достигается снижением CAC.
    result = goal_seek(
        doc,
        "customer_dynamics.acquisition_cost_per_customer",
        "ltv_to_cac_ratio",
        12.0,
        projection_months=_PM,
    )
    assert result.reached
    assert result.threshold is not None
    # При найденном пороге метрика действительно удовлетворяет цели.
    achieved = evaluate(
        doc,
        {"customer_dynamics.acquisition_cost_per_customer": result.threshold},
        projection_months=_PM,
    ).ltv_to_cac_ratio
    assert achieved is not None and achieved >= 12.0 - 1e-6


def test_goal_seek_reports_unreachable() -> None:
    # Недостижимая цель: runway >= 999 месяцев кручением налоговой ставки.
    result = goal_seek(
        _document(),
        "core.effective_tax_rate",
        "runway_months",
        999.0,
        projection_months=_PM,
    )
    assert not result.reached
    assert result.threshold is None
    assert result.plausibility == "unreachable"
