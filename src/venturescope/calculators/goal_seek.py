"""Детерминированный goal-seek поверх Simple Subscription V1.

Узкий функциональный шов (L1-lite) между пакетом ``lever_advisor`` и
калькулятором: наружу отдаются только ``evaluate`` / ``list_levers`` /
``goal_seek`` и их dataclass'ы. Без ``Protocol`` и реестра — появится второй
калькулятор, извлечём интерфейс из этих трёх функций.

Goal-seek перегоняет модель десятки раз (сетка + бисекция × несколько рычагов),
поэтому использует ДЕШЁВЫЙ путь: ``_collect_inputs → _override_input →
_build_monthly_rows → _build_summary → метрика``, БЕЗ торнадо и Monte Carlo.
Именно поэтому модуль живёт внутри ``calculators/`` — ему нужны приватные хелперы
калькулятора, наружу они не утекают.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from venturescope.contracts import BusinessDocument

from .subscription_recurring import (
    _analysis_inputs,
    _bounds_for_path,
    _build_monthly_rows,
    _build_summary,
    _collect_inputs,
    _input_field_name,
    _metric_snapshot,
    _override_input,
    _uncertainty_range_for,
)

MetricName = Literal[
    "break_even_month",
    "runway_months",
    "ending_cash",
    "minimum_capital_required",
    "ltv_to_cac_ratio",
]

Direction = Literal["at_least", "at_most"]
Plausibility = Literal["in_range", "stretch", "unreachable"]

# Направление «хорошего» по умолчанию для каждой метрики.
DEFAULT_DIRECTION: dict[MetricName, Direction] = {
    "break_even_month": "at_most",
    "runway_months": "at_least",
    "ending_cash": "at_least",
    "minimum_capital_required": "at_most",
    "ltv_to_cac_ratio": "at_least",
}

# Человекочитаемые подписи рычагов (для UI-модуля).
_LEVER_LABELS: dict[str, str] = {
    "revenue_streams[0].price_per_unit": "Price per unit",
    "revenue_streams[0].variable_cost_per_unit": "Variable cost per unit",
    "customer_dynamics.monthly_churn_rate": "Monthly churn rate",
    "customer_dynamics.acquisition_cost_per_customer": "CAC",
    "core.opex_salaries_monthly": "Salaries (monthly)",
    "core.opex_rent_utilities_monthly": "Rent & utilities (monthly)",
    "core.opex_other_monthly": "Other opex (monthly)",
    "core.capex_initial": "Initial capex",
    "core.fixed_serving_cost_monthly": "Fixed serving cost (monthly)",
    "core.effective_tax_rate": "Effective tax rate",
}

# Алгоритмические константы поиска (НЕ доменные числа): разрешение сетки и
# во сколько раз расширяем поиск над текущим значением, если верхней границы нет.
_GRID_POINTS = 48
_BISECTION_STEPS = 24
_OPEN_TOP_EXPANSION = 20.0


class GoalSeekError(RuntimeError):
    """Документ не пригоден для расчёта (калькулятор бы вернул BLOCKED)."""


@dataclass(frozen=True, slots=True)
class MetricValues:
    """Значения целевых метрик за один прогон калькулятора."""

    break_even_month: float | None
    runway_months: float | None
    ending_cash: float | None
    minimum_capital_required: float | None
    ltv_to_cac_ratio: float | None

    def get(self, metric: MetricName) -> float | None:
        return getattr(self, metric)


@dataclass(frozen=True, slots=True)
class LeverSpec:
    """Описание одного рычага, который можно крутить в goal-seek."""

    path: str
    label: str
    current: float
    lower_bound: float
    upper_bound: float | None
    uncertainty_low: float
    uncertainty_high: float


@dataclass(frozen=True, slots=True)
class GoalSeekResult:
    """Результат поиска порога для одного рычага."""

    lever_path: str
    lever_label: str
    metric: MetricName
    direction: Direction
    target_value: float
    base_value: float | None
    current_lever_value: float
    threshold: float | None
    reached: bool
    plausibility: Plausibility
    stretch_factor: float | None


# --------------------------------------------------------------------------- #
# Внутренние хелперы                                                           #
# --------------------------------------------------------------------------- #


def _inputs_or_raise(document: BusinessDocument, *, projection_months: int):
    errors: list[str] = []
    warnings: list[str] = []
    inputs = _collect_inputs(
        document, projection_months=projection_months, errors=errors, warnings=warnings
    )
    if inputs is None or errors:
        raise GoalSeekError("; ".join(errors) or "Document is not calculable.")
    return inputs


def _metrics_from_inputs(inputs, *, projection_months: int) -> MetricValues:
    rows = _build_monthly_rows(inputs, projection_months)
    snapshot = _metric_snapshot(_build_summary(inputs, rows))
    return MetricValues(
        break_even_month=snapshot.break_even_month,
        runway_months=snapshot.runway_months,
        ending_cash=snapshot.ending_cash,
        minimum_capital_required=snapshot.minimum_capital_required,
        ltv_to_cac_ratio=snapshot.ltv_to_cac_ratio,
    )


def _satisfies(value: float | None, direction: Direction, target: float) -> bool:
    if value is None:
        # None трактуем как «худший случай»: break_even не достигнут и т.п.
        return False
    return value >= target if direction == "at_least" else value <= target


def _plausibility(threshold: float, lever: LeverSpec) -> tuple[Plausibility, float | None]:
    if lever.uncertainty_low <= threshold <= lever.uncertainty_high:
        return "in_range", None
    # Кратность выхода за реалистичный диапазон — сам по себе сигнал.
    if threshold > lever.uncertainty_high and lever.uncertainty_high > 0:
        return "stretch", threshold / lever.uncertainty_high
    if threshold < lever.uncertainty_low and threshold > 0:
        return "stretch", lever.uncertainty_low / threshold
    return "stretch", None


# --------------------------------------------------------------------------- #
# Публичный L1-lite шов                                                        #
# --------------------------------------------------------------------------- #


def evaluate(
    document: BusinessDocument,
    overrides: dict[str, float],
    *,
    projection_months: int,
) -> MetricValues:
    """Дешёвый прогон калькулятора с переопределением рычагов (run_what_if)."""
    inputs = _inputs_or_raise(document, projection_months=projection_months)
    for path, value in overrides.items():
        if _input_field_name(path) is None:
            raise GoalSeekError(f"Unknown lever path: {path}")
        inputs = _override_input(inputs, path, value)
    return _metrics_from_inputs(inputs, projection_months=projection_months)


def list_levers(document: BusinessDocument, *, projection_months: int) -> list[LeverSpec]:
    """Рычаги, доступные goal-seek = набор торнадо (``_analysis_inputs``)."""
    inputs = _inputs_or_raise(document, projection_months=projection_months)
    levers: list[LeverSpec] = []
    for input_value in _analysis_inputs(inputs):
        uncertainty = _uncertainty_range_for(input_value)
        if uncertainty is None:
            continue
        lower, upper = _bounds_for_path(input_value.path)
        levers.append(
            LeverSpec(
                path=input_value.path,
                label=_LEVER_LABELS.get(input_value.path, input_value.path),
                current=input_value.value,
                lower_bound=lower if lower is not None else 0.0,
                upper_bound=upper,
                uncertainty_low=uncertainty.low,
                uncertainty_high=uncertainty.high,
            )
        )
    return levers


def goal_seek(
    document: BusinessDocument,
    lever_path: str,
    metric: MetricName,
    target_value: float,
    *,
    projection_months: int,
    direction: Direction | None = None,
) -> GoalSeekResult:
    """Ищет значение рычага, при котором метрика удовлетворяет цели.

    Алгоритм: грубая сетка по диапазону поиска → находим ближайший к текущему
    значению узел, удовлетворяющий цели → бисекция границы satisfied/unsatisfied.
    Если ни один узел не удовлетворяет → ``unreachable``.
    """
    direction = direction or DEFAULT_DIRECTION[metric]
    levers = {
        lever.path: lever for lever in list_levers(document, projection_months=projection_months)
    }
    if lever_path not in levers:
        raise GoalSeekError(f"Lever not available for goal-seek: {lever_path}")
    lever = levers[lever_path]

    base_value = evaluate(document, {}, projection_months=projection_months).get(metric)

    def metric_at(x: float) -> float | None:
        return evaluate(document, {lever_path: x}, projection_months=projection_months).get(metric)

    # База уже удовлетворяет цели — крутить ничего не надо.
    if _satisfies(base_value, direction, target_value):
        return GoalSeekResult(
            lever_path=lever_path,
            lever_label=lever.label,
            metric=metric,
            direction=direction,
            target_value=target_value,
            base_value=base_value,
            current_lever_value=lever.current,
            threshold=lever.current,
            reached=True,
            plausibility="in_range",
            stretch_factor=None,
        )

    # Диапазон поиска. Верх: жёсткая граница, иначе расширяем над текущим.
    search_lo = lever.lower_bound
    if lever.upper_bound is not None:
        search_hi = lever.upper_bound
    else:
        search_hi = max(lever.current, 1.0) * _OPEN_TOP_EXPANSION

    # Сетка кандидатов (включая текущее значение).
    step = (search_hi - search_lo) / _GRID_POINTS
    grid = [search_lo + step * i for i in range(_GRID_POINTS + 1)]
    grid.append(lever.current)
    grid = sorted(set(grid))

    satisfying = [x for x in grid if _satisfies(metric_at(x), direction, target_value)]
    if not satisfying:
        return GoalSeekResult(
            lever_path=lever_path,
            lever_label=lever.label,
            metric=metric,
            direction=direction,
            target_value=target_value,
            base_value=base_value,
            current_lever_value=lever.current,
            threshold=None,
            reached=False,
            plausibility="unreachable",
            stretch_factor=None,
        )

    # Ближайший к текущему узел, удовлетворяющий цели — самое лёгкое движение.
    best = min(satisfying, key=lambda x: abs(x - lever.current))

    # Подбираем «несатисфайный» соседний узел со стороны текущего, чтобы получить
    # скобку [unsat, sat] и уточнить границу бисекцией.
    unsat_side: float | None = None
    for x in grid:
        if not _satisfies(metric_at(x), direction, target_value):
            if (best > lever.current and lever.current <= x < best) or (
                best < lever.current and best < x <= lever.current
            ):
                if unsat_side is None or abs(x - best) < abs(unsat_side - best):
                    unsat_side = x

    threshold = best
    if unsat_side is not None:
        lo, hi = sorted((unsat_side, best))
        sat_is_high = _satisfies(metric_at(hi), direction, target_value)
        for _ in range(_BISECTION_STEPS):
            mid = (lo + hi) / 2
            if _satisfies(metric_at(mid), direction, target_value) == sat_is_high:
                hi = mid
            else:
                lo = mid
        # Возвращаем satisfied-сторону границы.
        threshold = hi if sat_is_high else lo

    plausibility, stretch_factor = _plausibility(threshold, lever)
    return GoalSeekResult(
        lever_path=lever_path,
        lever_label=lever.label,
        metric=metric,
        direction=direction,
        target_value=target_value,
        base_value=base_value,
        current_lever_value=lever.current,
        threshold=threshold,
        reached=True,
        plausibility=plausibility,
        stretch_factor=stretch_factor,
    )


__all__ = [
    "DEFAULT_DIRECTION",
    "Direction",
    "GoalSeekError",
    "GoalSeekResult",
    "LeverSpec",
    "MetricName",
    "MetricValues",
    "Plausibility",
    "evaluate",
    "goal_seek",
    "list_levers",
]
