"""Sidebar Settings tab — runtime knobs for the search subagent.

Three controls (intentionally narrow — see `docs/search-integration/plan.md`):
- max_tool_calls — agent budget per field
- max_parallel_searches — concurrency within one agent turn
- adk_model — Gemini grounded-search model

Persistence is **session-only**: ``st.session_state`` keys hold the
overrides for the lifetime of the browser tab. A refresh resets to the
env-configured defaults from :class:`SearchSettings`. This avoids any
DB migration / cookie management on MVP — the next iteration can move
to per-conversation persistence (``Conversation.meta`` JSONB) if users
need it.

``build_session_budget()`` reads the session state and returns a
``SearchBudget`` to pass into ``search_field(budget=...)``. Callers do
not need to know which knobs the user touched.
"""

from __future__ import annotations

from typing import Final

import streamlit as st

from venturescope.search.config import SearchSettings, get_search_settings
from venturescope.search.schema import SearchBudget

# Session-state keys. Centralised so app.py can clear them if needed.
KEY_MAX_TOOL_CALLS: Final = "search.max_tool_calls"
KEY_MAX_PARALLEL: Final = "search.max_parallel_searches"
KEY_ADK_MODEL: Final = "search.adk_model"
KEY_TOP_K: Final = "search.top_k"

_ADK_MODEL_CHOICES: Final = (
    "gemini-3.5-flash",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
)


def _defaults() -> SearchSettings:
    return get_search_settings()


def render_settings_panel() -> None:
    """Render the sidebar settings tab.

    Streamlit widgets with explicit ``key=...`` write through to
    ``st.session_state`` automatically. Reset clears the keys and
    forces a rerun so widgets pick up env defaults again.
    """
    defaults = _defaults()

    st.markdown("### Search behaviour")
    st.caption(
        "Tweak only when experimenting. Defaults come from the server's "
        "VENTURESCOPE_SEARCH_* env vars; refresh the page to reset to those."
    )

    st.slider(
        "Tool call budget per field",
        min_value=3,
        max_value=20,
        value=st.session_state.get(KEY_MAX_TOOL_CALLS, defaults.max_tool_calls),
        key=KEY_MAX_TOOL_CALLS,
        help=(
            "Max LLM tool calls the search agent can make for one field. "
            "Higher = better coverage on composite metrics but more cost."
        ),
    )

    st.slider(
        "Parallel searches per turn",
        min_value=1,
        max_value=8,
        value=st.session_state.get(KEY_MAX_PARALLEL, defaults.max_parallel_searches),
        key=KEY_MAX_PARALLEL,
        help=(
            "How many independent search_sub_metric calls run concurrently "
            "within one agent turn. Higher = faster wall time but more "
            "concurrent ADK load."
        ),
    )

    st.slider(
        "Top-K pages per sub-search",
        min_value=1,
        max_value=10,
        value=st.session_state.get(KEY_TOP_K, defaults.top_k),
        key=KEY_TOP_K,
        help=(
            "How many grounded URLs to fetch and map per sub-search. "
            "Higher = more sources to cross-check (less synthesis-only) "
            "but more fetches and map LLM calls."
        ),
    )

    current_model = st.session_state.get(KEY_ADK_MODEL, defaults.adk_model)
    try:
        current_index = _ADK_MODEL_CHOICES.index(current_model)
    except ValueError:
        current_index = 0
    st.selectbox(
        "ADK model",
        options=_ADK_MODEL_CHOICES,
        index=current_index,
        key=KEY_ADK_MODEL,
        help=(
            "Gemini model used for grounded search. flash = cheap and fast; "
            "pro = better recall on hard queries."
        ),
    )

    st.divider()
    if st.button("Reset to defaults", key="search.reset_btn"):
        for key in (KEY_MAX_TOOL_CALLS, KEY_MAX_PARALLEL, KEY_ADK_MODEL, KEY_TOP_K):
            st.session_state.pop(key, None)
        st.rerun()

    with st.expander("Active values"):
        active_tool_calls = st.session_state.get(KEY_MAX_TOOL_CALLS, defaults.max_tool_calls)
        active_parallel = st.session_state.get(KEY_MAX_PARALLEL, defaults.max_parallel_searches)
        active_model = st.session_state.get(KEY_ADK_MODEL, defaults.adk_model)
        active_top_k = st.session_state.get(KEY_TOP_K, defaults.top_k)
        st.code(
            f"max_tool_calls       = {active_tool_calls}\n"
            f"max_parallel_search  = {active_parallel}\n"
            f"adk_model            = {active_model}\n"
            f"top_k                = {active_top_k}",
            language="text",
        )


def build_session_budget() -> SearchBudget | None:
    """Return a SearchBudget reflecting the user's UI overrides.

    Returns ``None`` if nothing was tweaked — the planner can then pass
    ``None`` straight through to ``search_field``, letting the search
    module use its own env defaults. This makes the override layering
    explicit and keeps the search module ignorant of Streamlit.

    Safe to call outside a Streamlit context (e.g. from tests or scripts):
    when ``st.session_state`` is unavailable it returns ``None`` rather
    than raising.
    """
    try:
        # Touch session_state once to detect ambient context; downstream
        # ``.get`` calls would raise the same way.
        state = st.session_state  # noqa: F841
    except Exception:
        return None
    if (
        KEY_MAX_TOOL_CALLS not in st.session_state
        and KEY_MAX_PARALLEL not in st.session_state
        and KEY_ADK_MODEL not in st.session_state
        and KEY_TOP_K not in st.session_state
    ):
        return None
    return SearchBudget(
        max_tool_calls=st.session_state.get(KEY_MAX_TOOL_CALLS),
        max_parallel_searches=st.session_state.get(KEY_MAX_PARALLEL),
        adk_model=st.session_state.get(KEY_ADK_MODEL),
        top_k=st.session_state.get(KEY_TOP_K),
    )


__all__ = ["build_session_budget", "render_settings_panel"]
