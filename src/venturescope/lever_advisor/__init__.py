"""Lever Advisor (Pro) — goal-seek-поверх-торнадо советник по рычагам.

Бэкенд платной фичи: по свободной цели находит топ рычагов и пороговые значения.
UI, кнопка оплаты и рендер карточек — отдельные модули/ветки. См.
``docs/lever-advisor/design.md``.
"""

from __future__ import annotations

from venturescope.lever_advisor.entitlement import is_unlocked
from venturescope.lever_advisor.public import analyze_levers
from venturescope.lever_advisor.schema import (
    GoalSuggestion,
    GoalTarget,
    LeverAnalysis,
    LeverAnalysisStatus,
    LeverRecommendation,
)
from venturescope.lever_advisor.suggest import suggest_goals

__all__ = [
    "GoalSuggestion",
    "GoalTarget",
    "LeverAnalysis",
    "LeverAnalysisStatus",
    "LeverRecommendation",
    "analyze_levers",
    "is_unlocked",
    "suggest_goals",
]
