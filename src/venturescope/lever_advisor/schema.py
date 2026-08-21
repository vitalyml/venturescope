"""Контракт результата фичи «Анализ рычагов» (Pro).

Форма заточена под рендер UI-модулем: короткий ``verdict`` + до трёх
``recommendations`` (карточки). Числа авторитетны — берутся из детерминированного
``goal_seek``, не из текста LLM.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from venturescope.calculators.goal_seek import Direction, MetricName, Plausibility


class LeverAnalysisStatus(str, Enum):
    """Итоговый статус анализа."""

    OK = "ok"
    UNSUPPORTED_GOAL = "unsupported_goal"
    NO_REACHABLE_LEVER = "no_reachable_lever"
    BLOCKED = "blocked"


class GoalTarget(BaseModel):
    """Цель пользователя, разложенная в проверяемое условие."""

    metric: MetricName = Field(..., description="Метрика калькулятора, на которую нацелена цель.")
    direction: Direction = Field(
        ..., description="Направление: at_least (не меньше) или at_most (не больше) порога."
    )
    target_value: float = Field(..., description="Числовой порог цели в единицах метрики.")
    restated: str = Field(
        ..., description="Цель, переформулированная одной фразой на языке метрики."
    )


class LeverRecommendation(BaseModel):
    """Одна карточка: какой рычаг и до какого значения крутить."""

    lever_path: str = Field(..., description="Dot-path рычага в BusinessDocument.")
    lever_label: str = Field(..., description="Человекочитаемая подпись рычага.")
    current_value: float = Field(..., description="Текущее значение рычага.")
    target_value: float | None = Field(
        None, description="Пороговое значение рычага для достижения цели; None если недостижимо."
    )
    delta_abs: float | None = Field(
        None, description="Абсолютное изменение от текущего к целевому значению."
    )
    plausibility: Plausibility = Field(
        ..., description="in_range / stretch / unreachable — насколько реалистичен порог."
    )
    stretch_factor: float | None = Field(
        None, description="Во сколько раз порог выходит за реалистичный диапазон (если stretch)."
    )
    reached: bool = Field(..., description="Достижима ли цель этим рычагом.")
    rationale: str = Field(..., description="Одна строка: почему именно этот рычаг (от LLM).")


class GoalSuggestion(BaseModel):
    """Цель, предложенная агентом на основе посчитанных результатов."""

    label: str = Field(..., description="Короткая подпись кнопки, ≤ 6 слов.")
    goal_text: str = Field(
        ...,
        description=(
            "Цель естественной фразой с конкретным порогом, выведенным из текущего "
            "числа; должна мапиться на одну из поддерживаемых метрик."
        ),
    )
    rationale: str = Field(
        ..., description="Одна строка: почему эта цель, со ссылкой на текущее значение."
    )


class GoalSuggestions(BaseModel):
    """Контейнер для structured-вывода предложений (1–2 цели)."""

    suggestions: list[GoalSuggestion] = Field(
        default_factory=list, description="1–2 цели, самая слабая метрика первой."
    )


class LeverAnalysis(BaseModel):
    """Полный результат, который рендерит UI-модуль."""

    status: LeverAnalysisStatus = Field(..., description="Итоговый статус анализа.")
    goal_text: str = Field(..., description="Исходная цель пользователя как есть.")
    target: GoalTarget | None = Field(
        None, description="Разложенная цель; None при unsupported_goal/blocked."
    )
    verdict: str = Field(..., description="Короткий вердикт сверху карточек.")
    recommendations: list[LeverRecommendation] = Field(
        default_factory=list, description="До трёх рычагов с целевыми значениями."
    )
    message: str | None = Field(
        None, description="Пояснение для unsupported_goal/blocked/no_reachable_lever."
    )


__all__ = [
    "GoalSuggestion",
    "GoalSuggestions",
    "GoalTarget",
    "LeverAnalysis",
    "LeverAnalysisStatus",
    "LeverRecommendation",
]
