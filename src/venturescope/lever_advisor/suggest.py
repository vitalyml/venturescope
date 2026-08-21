"""Агент сам предлагает цели, глядя на посчитанные результаты.

Один structured-LLM-вызов поверх grounding-контекста (в нём — KPI, торнадо).
Возвращает 1–2 ``GoalSuggestion`` с конкретными порогами из реальных чисел. На
любой ошибке — пустой список (UI деградирует к свободному вводу)."""

from __future__ import annotations

from venturescope.config import get_settings
from venturescope.contracts import BusinessDocument
from venturescope.conversation.freeform_context import build_freeform_context, idea_from_document
from venturescope.lever_advisor.config import LeverAdvisorSettings, get_lever_advisor_settings
from venturescope.lever_advisor.prompts import build_suggest_system
from venturescope.lever_advisor.schema import GoalSuggestion, GoalSuggestions
from venturescope.llm.client import LLMClient
from venturescope.llm.factory import LLMOverrides, build_llm
from venturescope.observability.logging import get_logger

log = get_logger(__name__)


def suggest_goals(
    document: BusinessDocument,
    *,
    llm: LLMClient | None = None,
    settings: LeverAdvisorSettings | None = None,
    grounding_context: str | None = None,
) -> list[GoalSuggestion]:
    """Предложить 1–2 цели на основе посчитанной модели. Пусто при любой ошибке."""
    settings = settings or get_lever_advisor_settings()
    if llm is None:
        llm = build_llm(get_settings(), overrides=LLMOverrides(model=settings.model))
    if grounding_context is None:
        grounding_context = build_freeform_context(
            document=document, idea=idea_from_document(document)
        )
    try:
        result = llm.structured(build_suggest_system(), grounding_context, GoalSuggestions)
    except Exception as exc:  # noqa: BLE001 — деградируем к свободному вводу
        log.warning("lever suggest_goals failed: %s" % type(exc).__name__)  # noqa: UP031
        return []
    return list(result.suggestions[:2])


__all__ = ["suggest_goals"]
