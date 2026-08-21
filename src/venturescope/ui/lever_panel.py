"""Streamlit-панель «Lever Advisor (Pro)».

Появляется в основном потоке после того, как все параметры собраны (разговор
``finalized`` и расчёт успешен). Платная фича: гейтинг через
``lever_advisor.is_unlocked``. Пока кнопка — **заглушка под оплату**: если не
разблокировано, отмечаем, что платёж ещё не подключён, и всё равно запускаем
анализ (preview). Реальную крипто-оплату подключит другая ветка — место под неё
помечено в ``_run``.

Поток целей: агент сам смотрит на посчитанные результаты и предлагает 1–2
конкретные цели (``suggest_goals``); плюс свободный ввод собственной цели. Выбор
любой цели запускает ``analyze_levers`` (полный grounding из разговора). Рендер —
вердикт + до трёх карточек «рычаг: сейчас → надо».
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

import streamlit as st

from venturescope.contracts import BusinessDocument
from venturescope.conversation.freeform_context import build_freeform_context, idea_from_document
from venturescope.lever_advisor import (
    GoalSuggestion,
    analyze_levers,
    is_unlocked,
    suggest_goals,
)
from venturescope.lever_advisor.schema import (
    LeverAnalysis,
    LeverAnalysisStatus,
    LeverRecommendation,
)

if TYPE_CHECKING:
    from venturescope.conversation.manager import ConversationManager, ConversationView

_DEFAULT_PROJECTION_MONTHS = 24

_PLAUSIBILITY_BADGE = {
    "in_range": "✅ realistic",
    "stretch": "⚠️ a stretch",
    "unreachable": "⛔ unreachable",
}


def render_lever_advisor_panel(
    *,
    manager: ConversationManager,
    conversation_id: UUID,
    history: ConversationView,
) -> None:
    """Отрисовать секцию советника по рычагам (только когда анализ закончен)."""
    if history.status != "finalized":
        return
    document = manager.latest_business_document(conversation_id)
    if document is None or not _calc_succeeded(document):
        return

    st.divider()
    st.subheader("🎯 Lever Advisor — Pro")
    st.caption(
        "Which levers to move — and to what value — to hit a goal, with an honest "
        "realism check on each."
    )

    grounding = _grounding_context(history=history, document=document)
    projection_months = _projection_months(document)
    unlocked = is_unlocked(conversation_id=str(conversation_id))

    # Агент смотрит на результаты и сам предлагает цели (кэш на разговор).
    suggestions = _get_suggestions(conversation_id, document, grounding)
    lock = "" if unlocked else "🔒 "
    if suggestions:
        st.markdown("**Looking at your numbers, here's what I'd work on:**")
        for index, suggestion in enumerate(suggestions):
            if st.button(
                f"{lock}{suggestion.label}",
                key=f"lever_sugg_{conversation_id}_{index}",
                type="primary",
            ):
                _run(
                    conversation_id,
                    document,
                    suggestion.goal_text,
                    unlocked=unlocked,
                    projection_months=projection_months,
                    grounding=grounding,
                )
            st.caption(suggestion.rationale)

    # Свободный ввод собственной цели (вместо статичного «Custom goal…»).
    st.markdown("**Or set your own goal:**")
    own_goal = st.text_input(
        "Describe a goal in your own words",
        key=f"lever_own_{conversation_id}",
        placeholder="e.g. break even within a year · cut the capital I need · LTV:CAC above 3",
        label_visibility="collapsed",
    )
    if st.button(f"{lock}Analyze my goal", key=f"lever_own_run_{conversation_id}"):
        _run(
            conversation_id,
            document,
            own_goal,
            unlocked=unlocked,
            projection_months=projection_months,
            grounding=grounding,
        )

    _render_result(conversation_id)


def _get_suggestions(
    conversation_id: UUID, document: BusinessDocument, grounding: str
) -> list[GoalSuggestion]:
    """Предложения агента по целям — считаются один раз на разговор и кэшируются."""
    key = f"lever_suggestions_{conversation_id}"
    if key not in st.session_state:
        with st.spinner("Reading your results…"):
            st.session_state[key] = suggest_goals(document, grounding_context=grounding)
    return st.session_state[key]


def _run(
    conversation_id: UUID,
    document: BusinessDocument,
    goal_text: str,
    *,
    unlocked: bool,
    projection_months: int,
    grounding: str,
) -> None:
    if not goal_text.strip():
        st.warning("Enter a goal first.")
        return

    if not unlocked:
        # ── Задел под оплату ──────────────────────────────────────────────
        # Здесь будет платёжный поток (крипта, другая ветка): дождаться оплаты,
        # выставить флаг, который удовлетворит ``is_unlocked``, и только потом
        # запускать. Пока — заглушка: помечаем и продолжаем (preview).
        st.info("Payment is not wired up yet — running the analysis as a preview.")

    try:
        with st.spinner("Analyzing levers…"):
            analysis = analyze_levers(
                document,
                goal_text,
                projection_months=projection_months,
                grounding_context=grounding,
            )
    except Exception as exc:  # noqa: BLE001 — surface any backend failure to the user
        st.error(f"Lever analysis failed: {type(exc).__name__}: {exc}")
        return
    st.session_state[f"lever_result_{conversation_id}"] = analysis


def _render_result(conversation_id: UUID) -> None:
    analysis: LeverAnalysis | None = st.session_state.get(f"lever_result_{conversation_id}")
    if analysis is None:
        return

    if analysis.status is LeverAnalysisStatus.UNSUPPORTED_GOAL:
        st.warning(
            "This goal can't be mapped to a metric the model computes. "
            + (analysis.message or "Try a goal about break-even, runway, cash, or LTV:CAC.")
        )
        return
    if analysis.status is LeverAnalysisStatus.BLOCKED:
        st.error(analysis.verdict + (f" ({analysis.message})" if analysis.message else ""))
        return

    st.markdown(f"**{analysis.verdict}**")
    if analysis.status is LeverAnalysisStatus.NO_REACHABLE_LEVER and analysis.message:
        st.caption(analysis.message)

    if not analysis.recommendations:
        return

    columns = st.columns(len(analysis.recommendations))
    for column, rec in zip(columns, analysis.recommendations, strict=True):
        with column:
            _render_card(rec)


def _render_card(rec: LeverRecommendation) -> None:
    badge = _PLAUSIBILITY_BADGE.get(rec.plausibility, rec.plausibility)
    st.markdown(f"**{rec.lever_label}**")
    if rec.reached and rec.target_value is not None:
        delta = rec.target_value - rec.current_value
        st.markdown(f"### {_fmt(rec.current_value)} → {_fmt(rec.target_value)}")
        st.caption(f"change: {'+' if delta >= 0 else ''}{_fmt(delta)}  ·  {badge}")
        if rec.plausibility == "stretch" and rec.stretch_factor:
            st.caption(f"≈ {rec.stretch_factor:.1f}× outside the realistic range")
    else:
        st.markdown(f"### {_fmt(rec.current_value)} → —")
        st.caption(f"{badge}")
    st.write(rec.rationale)


def _grounding_context(*, history: ConversationView, document: BusinessDocument) -> str:
    """Полный grounding из разговора (транскрипт + поисковые запросы) через общий
    сборщик ``build_freeform_context``. Декомпозиция/KPI/торнадо берутся из документа."""
    transcript = [
        {"role": m.role, "content": m.content}
        for m in history.messages
        if m.role in ("user", "assistant") and (m.content or "").strip()
    ]
    queries: list[str] = []
    seen: set[str] = set()
    for message in history.messages:
        for event in message.planner_events or []:
            query = getattr(event, "query", None)
            if getattr(event, "kind", None) == "sub_search" and query and query not in seen:
                seen.add(query)
                queries.append(query)

    idea = idea_from_document(document)
    if history.detected_profile:
        idea["profile_name"] = history.detected_profile
    return build_freeform_context(
        document=document,
        idea=idea,
        transcript=transcript,
        research_queries=queries,
    )


def _projection_months(document: BusinessDocument) -> int:
    """Тот же горизонт, что использовал отображаемый расчёт (иначе дефолт)."""
    try:
        sr = document.computed.subscription_recurring  # type: ignore[union-attr]
        ctx = sr.calculation_context if sr else None
        if ctx and ctx.projection_months:
            return int(ctx.projection_months)
    except Exception:  # noqa: BLE001
        pass
    return _DEFAULT_PROJECTION_MONTHS


def _calc_succeeded(document: BusinessDocument) -> bool:
    try:
        sr = document.computed.subscription_recurring  # type: ignore[union-attr]
        return sr is not None and str(getattr(sr.status, "value", sr.status)) == "SUCCESS"
    except Exception:  # noqa: BLE001
        return False


def _fmt(value: float) -> str:
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


__all__ = ["render_lever_advisor_panel"]
