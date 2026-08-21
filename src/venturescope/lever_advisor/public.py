"""Единственная точка входа фичи «Анализ рычагов».

UI-модуль вызывает ``analyze_levers(document, goal_text, ...)`` после проверки
``entitlement.is_unlocked``. Возвращает ``LeverAnalysis``, который UI рендерит
(вердикт + карточки). Сам UI и кнопку оплаты этот пакет не делает.
"""

from __future__ import annotations

from venturescope.calculators.goal_seek import GoalSeekError, list_levers
from venturescope.config import get_settings
from venturescope.contracts import BusinessDocument
from venturescope.conversation.freeform_context import build_freeform_context, idea_from_document
from venturescope.lever_advisor.agent import run_lever_agent
from venturescope.lever_advisor.config import LeverAdvisorSettings, get_lever_advisor_settings
from venturescope.lever_advisor.prompts import format_lever_context
from venturescope.lever_advisor.schema import LeverAnalysis, LeverAnalysisStatus
from venturescope.llm.client import LLMClient
from venturescope.llm.factory import LLMOverrides, build_llm


def analyze_levers(
    document: BusinessDocument,
    goal_text: str,
    *,
    projection_months: int,
    llm: LLMClient | None = None,
    settings: LeverAdvisorSettings | None = None,
    grounding_context: str | None = None,
) -> LeverAnalysis:
    """Найти топ рычагов и пороги под цель ``goal_text``.

    ``grounding_context`` — полный Markdown-блок законченного анализа от
    ``conversation.freeform_context.build_freeform_context`` (идея, параметры с
    декомпозицией, KPI, торнадо, транскрипт, лог поиска). Его собирает
    вызывающая сторона по данным разговора. Если не передан (например, standalone
    Calculator-таб без разговора) — строим документ-only тем же сборщиком.

    ``llm`` обычно передаёт UI (с сильной моделью); если None — строим сами по
    ``settings.model``. ``projection_months`` — тот же горизонт, что у
    отображаемого расчёта.
    """
    settings = settings or get_lever_advisor_settings()
    if llm is None:
        llm = build_llm(get_settings(), overrides=LLMOverrides(model=settings.model))

    # Документ должен считаться (иначе рычагов нет).
    try:
        levers = list_levers(document, projection_months=projection_months)
    except GoalSeekError as exc:
        return LeverAnalysis(
            status=LeverAnalysisStatus.BLOCKED,
            goal_text=goal_text,
            target=None,
            verdict="The business document is not calculable, so levers cannot be analyzed.",
            recommendations=[],
            message=str(exc),
        )
    if not levers:
        return LeverAnalysis(
            status=LeverAnalysisStatus.BLOCKED,
            goal_text=goal_text,
            target=None,
            verdict="No analyzable levers were found for this business.",
            recommendations=[],
            message="list_levers returned an empty set.",
        )

    # Полный grounding: разговорный контекст от вызывающей стороны, иначе документ-only.
    if grounding_context is None:
        grounding_context = build_freeform_context(
            document=document, idea=idea_from_document(document)
        )

    return run_lever_agent(
        document=document,
        goal_text=goal_text,
        llm=llm,
        settings=settings,
        projection_months=projection_months,
        lever_context=format_lever_context(levers),
        grounding_context=grounding_context,
    )


__all__ = ["analyze_levers"]
