"""Minimal Streamlit app for manually checking the router flow."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

from venturescope.config import get_settings
from venturescope.observability.logging import configure_logging
from venturescope.router import (
    AnswerKind,
    RouterResolution,
    RouterResult,
    RouterSession,
    RouterStep,
    UserAnswer,
    continue_router_dialog,
    start_router_dialog,
)
from venturescope.router.config import DEFAULT_AGENT_MODEL, DEFAULT_CLASSIFIER_MODEL


def main() -> None:
    """Render the manual router check UI."""
    st.set_page_config(page_title="VentureScope Router Check")
    configure_logging(get_settings())

    st.session_state.setdefault("router_session", None)
    st.session_state.setdefault("router_step", None)

    with st.form("router_start"):
        idea = st.text_area(
            "Business idea",
            placeholder="B2B SaaS for marketing analytics...",
            height=120,
        )
        submitted = st.form_submit_button("Start router")

    if submitted and idea.strip():
        session = start_router_dialog(
            idea.strip(),
            agent_model=DEFAULT_AGENT_MODEL,
            classifier_model=DEFAULT_CLASSIFIER_MODEL,
        )
        _store_step(continue_router_dialog(session))

    step: RouterStep | None = st.session_state.router_step
    if step is None:
        return

    if step.question is not None:
        _render_question(step)
    elif step.result is not None:
        _render_result(step.result)
    else:
        st.error(step.error or "Router failed.")


def _render_question(step: RouterStep) -> None:
    """Render the active router question and answer controls."""
    question = step.question
    if question is None:
        return

    # Let the user answer with a suggested option or custom text.
    st.subheader(question.text)
    if question.reason:
        st.caption(question.reason)
    option_labels = {option.label: option for option in question.options}
    selected_label = st.pills(
        "Suggested answers",
        options=list(option_labels),
        label_visibility="collapsed",
    )
    if selected_label and st.button("Use selected answer", type="primary"):
        selected = option_labels[selected_label]
        _continue_with_answer(UserAnswer(kind=AnswerKind.OPTION, option_id=selected.id))
        st.rerun()

    if question.allow_free_text:
        with st.form("router_answer"):
            answer_text = st.text_input("Custom answer")
            submitted = st.form_submit_button("Send")
        if submitted and answer_text.strip():
            _continue_with_answer(UserAnswer(kind=AnswerKind.TEXT, text=answer_text.strip()))
            st.rerun()


def _continue_with_answer(answer: UserAnswer) -> None:
    """Advance the router with one user answer."""
    session: RouterSession = st.session_state.router_session
    _store_step(continue_router_dialog(session, answer))


def _store_step(step: RouterStep) -> None:
    st.session_state.router_session = step.session
    st.session_state.router_step = step


def _render_result(result: RouterResult) -> None:
    """Render the final router result."""
    if result.error:
        st.error(result.error)

    if result.resolution != RouterResolution.RESOLVED:
        st.subheader("Revenue model not resolved")
        st.write(f"Resolution: {_resolution_label(result.resolution)}")
        if result.missing_fields:
            fields = ", ".join(_missing_fields_label(result.missing_fields))
            st.write(f"Missing fields: {fields}")
        st.write(result.reasoning)
        if result.all_profile_probabilities:
            with st.expander("Classifier scores"):
                st.caption("These scores are not a final classification.")
                for profile_name, probability in result.all_profile_probabilities.items():
                    st.metric(profile_name, f"{probability}%")
        _render_dialogue(result)
        return

    st.subheader("Selected profiles")
    if result.selected_profiles:
        for profile in result.selected_profiles:
            value = f"{profile.probability}%" if result.all_profile_probabilities else "selected"
            st.metric(profile.profile_name, value)
        if result.agent_confidence is not None:
            st.caption(f"Agent confidence: {result.agent_confidence}%")
    else:
        st.write("No profile selected.")
    st.write(result.reasoning)

    _render_dialogue(result)


def _render_dialogue(result: RouterResult) -> None:
    """Render the dialogue transcript attached to a router result."""
    with st.expander("Dialogue"):
        for turn in result.dialogue:
            st.markdown(f"- **{turn.role}**: {turn.content}")
            if turn.reason:
                st.caption(turn.reason)


def _resolution_label(resolution: RouterResolution) -> str:
    """Return a user-facing label for a router resolution."""
    return {
        RouterResolution.RESOLVED: "Resolved",
        RouterResolution.INSUFFICIENT_INFORMATION: "Insufficient information",
        RouterResolution.MONETIZATION_NOT_DEFINED: "Monetization not defined",
        RouterResolution.OUT_OF_TAXONOMY: "Outside current revenue taxonomy",
        RouterResolution.USER_CHOSE_TO_STOP: "Stopped by user",
    }[resolution]


def _missing_fields_label(fields: list[str]) -> list[str]:
    """Return user-facing labels for unresolved missing fields."""
    labels = {
        "product": "product",
        "customer": "customer",
        "monetization": "monetization",
        "pricing": "pricing",
        "ownership": "ownership",
    }
    return [labels.get(field, field) for field in fields]


def run() -> None:
    """Run this module through Streamlit's CLI."""
    from streamlit.web import cli as streamlit_cli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
    raise SystemExit(streamlit_cli.main())


if __name__ == "__main__":
    main()
