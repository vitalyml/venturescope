"""VentureScope Streamlit app."""

import html
import re
from datetime import datetime
from hashlib import blake2s
from typing import Any
from uuid import UUID, uuid4

import streamlit as st
import streamlit.components.v1 as components
from sqlalchemy import text

from venturescope.config import get_settings
from venturescope.conversation.checkpointer import build_checkpointer, build_checkpointer_pool
from venturescope.conversation.graph import GRAPH_NODE_NAMES, build_graph
from venturescope.conversation.manager import (
    SEED_GREETING,
    ConversationManager,
    ManagerError,
    TurnInProgressError,
)
from venturescope.conversation.router_adapter import build_router
from venturescope.db.engine import SessionLocal, get_engine
from venturescope.observability.logging import configure_logging
from venturescope.planner import build_planner_graph
from venturescope.search.events import ResearchEvent

_CHAT_INPUT_FOCUS_FLAG = "restore_chat_input_focus"
_CHAT_INPUT_FOCUS_NONCE = "chat_input_focus_nonce"
_CHAT_INPUT_SELECTOR = 'textarea[aria-label="Your message"]:not([disabled])'

_TURN_NODE_LABELS: dict[str, str] = {
    "route_if_needed": "Detecting business profile",
    "planner_step": "Planning the next question and extracting fields",
    "persist": "Saving conversation state",
}


def _format_progress_log(node_name: str, updates: dict[str, Any]) -> list[str]:
    """Translate a graph node event into bullet points for the live log."""
    lines: list[str] = []
    if node_name == "route_if_needed":
        profile = updates.get("detected_profile")
        if profile:
            confidence = updates.get("detected_profile_confidence")
            conf_str = (
                f" ({confidence:.0%} confidence)" if isinstance(confidence, int | float) else ""
            )
            lines.append(f"detected profile: **{profile}**{conf_str}")
        elif updates.get("assistant_reply") and updates.get("router_session"):
            lines.append("router needs more info to pick a profile")
    elif node_name == "planner_step":
        searches = updates.get("planner_turn_searches") or []
        for s in searches:
            if not isinstance(s, dict):
                continue
            query = str(s.get("query") or "").strip()
            if not query:
                continue
            outcome = str(s.get("outcome") or "").strip()
            outcome_label = _SEARCH_OUTCOME_LABELS.get(outcome, outcome) if outcome else ""
            urls = s.get("source_urls") or []
            tail = ""
            if outcome_label:
                tail += f" → {outcome_label}"
            if isinstance(urls, list) and urls:
                tail += f" ({len(urls)} source{'s' if len(urls) > 1 else ''})"
            lines.append(f"🔍 web search: «{query}»{tail}")
        target = updates.get("planner_target_field")
        if target:
            short = str(target).rsplit(".", 1)[-1]
            lines.append(f"asking about: `{short}`")
        suggestions = updates.get("suggested_answers")
        if isinstance(suggestions, list) and suggestions:
            lines.append(f"prepared {len(suggestions)} suggested answer(s)")
        if updates.get("status") == "finalized":
            lines.append("conversation finalized — all required fields collected")
        elif updates.get("status") == "failed":
            lines.append("planner aborted")
    return lines


_SEARCH_OUTCOME_LABELS: dict[str, str] = {
    "filled": "filled",
    "low_confidence": "low confidence",
    "no_data": "no usable data",
    "user_pending": "asked you",
    "noted": "noted",
}


def _inject_styles() -> None:
    # Sidebar conversation list styling, modelled after ChatGPT/Claude.
    #
    # Theme-awareness: every colour overlay is built with
    # `color-mix(in srgb, currentColor X%, transparent)`. `currentColor`
    # resolves to the sidebar's inherited text colour at the rule site, so the
    # same percentages produce dark overlays on a light theme and light
    # overlays on a dark theme — no fallback hacks.
    #
    # DOM anchoring: per-widget styling uses `.st-key-<key>` classes that
    # Streamlit 1.32+ emits when `st.container(key=...)` is used. This is the
    # supported, version-stable way to style a specific widget; previous
    # attempts wrapping the button in a raw `<div class="...">` markdown
    # didn't work because Streamlit renders subsequent widgets as siblings,
    # not children, of the markdown block.
    st.markdown(
        """
        <style>
        /* ---------- sidebar layout: tighter spacing ---------- */
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 0.75rem;
        }
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.1rem;
        }
        section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
            gap: 0.2rem;
            align-items: center;
        }

        /* ---------- main-area buttons keep their multi-line behaviour ---------- */
        div[data-testid="stButton"] > button {
            min-height: 2.4rem;
            height: auto;
            white-space: normal;
            text-align: left;
            justify-content: flex-start;
            border-radius: 0.5rem;
        }

        /* ---------- sidebar buttons (default): flat, compact, single-line ----------
           !important is used on layout-breaking properties only. Streamlit
           applies button styles via Emotion CSS-in-JS injected into <head>;
           those rules sometimes use inline-equivalent specificity that wins
           over later <body> rules. Forcing layout props guarantees the
           ChatGPT-style row regardless of Streamlit's defaults. */
        section[data-testid="stSidebar"] [data-testid="stButton"] > button {
            background: transparent !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
            color: inherit !important;
            font-weight: 400 !important;
            font-size: 0.875rem !important;
            line-height: 1.2 !important;
            padding: 0.45rem 0.65rem !important;
            min-height: 0 !important;
            height: auto !important;
            border-radius: 0.5rem !important;
            text-align: left !important;
            justify-content: flex-start !important;
            white-space: nowrap !important;
            transition: background-color 0.12s ease, border-color 0.12s ease,
                        opacity 0.12s ease;
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button > div {
            min-width: 0 !important;
            flex: 1 1 auto !important;
            overflow: hidden !important;
            justify-content: flex-start !important;
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button p {
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            white-space: nowrap !important;
            max-width: 100% !important;
            margin: 0 !important;
            text-align: left !important;
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
            background: color-mix(in srgb, currentColor 10%, transparent) !important;
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button:focus,
        section[data-testid="stSidebar"] [data-testid="stButton"] > button:focus-visible {
            box-shadow: none !important;
            outline: none !important;
        }
        /* ---------- "+ New chat" — primary CTA at the top ---------- */
        section[data-testid="stSidebar"] .st-key-vs_new_chat
        [data-testid="stButton"] > button {
            background: color-mix(in srgb, currentColor 12%, transparent) !important;
            border: 1px solid color-mix(in srgb, currentColor 14%, transparent) !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            padding: 0.55rem 0.8rem !important;
        }
        section[data-testid="stSidebar"] .st-key-vs_new_chat
        [data-testid="stButton"] > button:hover {
            background: color-mix(in srgb, currentColor 20%, transparent) !important;
            border-color: color-mix(in srgb, currentColor 22%, transparent) !important;
        }
        section[data-testid="stSidebar"] .st-key-vs_new_chat {
            margin-bottom: 0.5rem;
        }

        /* ---------- conversation list: pure HTML (no st.button) ----------
           Rendered as a single block of <a> links via st.markdown. This
           bypasses Streamlit's per-widget Emotion styling entirely, giving
           us full ChatGPT-style control over rows, hover, truncation, and
           the reveal-on-hover delete affordance. Navigation is via
           ?conv=<uuid> URL param; deletion is via ?delete=<uuid> handled
           server-side in _handle_pending_actions. */
        .vs-conv-list {
            display: flex;
            flex-direction: column;
            gap: 1px;
            margin-top: 0.25rem;
        }
        .vs-bucket {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            opacity: 0.55;
            padding: 0.95rem 0 0.25rem 0.65rem;
            line-height: 1;
        }
        .vs-bucket:first-child {
            padding-top: 0.4rem;
        }
        .vs-conv-row {
            position: relative;
            display: flex;
            align-items: center;
            border-radius: 0.5rem;
            transition: background-color 0.12s ease;
        }
        .vs-conv-row:hover {
            background: color-mix(in srgb, currentColor 10%, transparent);
        }
        .vs-conv-row.is-active {
            background: color-mix(in srgb, currentColor 18%, transparent);
            box-shadow: inset 3px 0 0 0 var(--primary-color, currentColor);
        }
        .vs-conv-row.is-active:hover {
            background: color-mix(in srgb, currentColor 24%, transparent);
        }
        .vs-conv-link {
            flex: 1 1 auto;
            min-width: 0;
            display: block;
            padding: 0.5rem 0.65rem;
            color: inherit !important;
            text-decoration: none !important;
            font-size: 0.875rem;
            line-height: 1.25;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .vs-conv-row.is-active .vs-conv-link {
            font-weight: 600;
        }
        .vs-conv-del {
            flex: 0 0 auto;
            display: flex;
            align-items: center;
            justify-content: center;
            width: 1.85rem;
            height: 1.85rem;
            margin-right: 0.2rem;
            border-radius: 0.4rem;
            color: inherit !important;
            text-decoration: none !important;
            font-size: 1.05rem;
            line-height: 1;
            opacity: 0;
            transition: opacity 0.12s ease, background-color 0.12s ease,
                        color 0.12s ease;
        }
        .vs-conv-row:hover .vs-conv-del {
            opacity: 0.55;
        }
        .vs-conv-del:hover {
            opacity: 1 !important;
            color: #ef4444 !important;
            background: color-mix(in srgb, #ef4444 16%, transparent);
        }

        /* ---------- suggested answers label ---------- */
        .vs-suggested-answers-label {
            font-size: 0.875rem;
            font-weight: 600;
            opacity: 0.7;
            margin: 0.75rem 0 0.35rem;
        }

        /* ---------- question plan panel ----------
           Collapsible plan of all field-acquisition questions. Always-visible
           header with progress bar + current question; collapsible body with
           full list. Each question is itself a <details> element so its
           sub-questions can be expanded or collapsed independently. */
        .vs-question-plan {
            border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
            border-radius: 0.65rem;
            padding: 0.75rem 0.9rem;
            margin: 0.25rem 0 0.85rem;
            background: color-mix(in srgb, currentColor 4%, transparent);
        }
        .vs-qp-header {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.4rem;
        }
        .vs-qp-title {
            font-weight: 600;
            font-size: 0.95rem;
        }
        .vs-qp-counter {
            font-size: 0.8rem;
            opacity: 0.7;
        }
        .vs-qp-bar {
            position: relative;
            height: 5px;
            background: color-mix(in srgb, currentColor 12%, transparent);
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.65rem;
        }
        .vs-qp-bar > div {
            height: 100%;
            background: color-mix(in srgb, #2563eb 80%, currentColor);
            transition: width 0.25s ease;
        }
        .vs-qp-current-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.6;
            margin-bottom: 0.25rem;
        }
        .vs-qp-current-wrap {
            margin: 0.25rem 0 0.5rem;
        }
        .vs-qp-all {
            margin-top: 0.35rem;
        }
        .vs-qp-all > summary {
            cursor: pointer;
            font-size: 0.85rem;
            font-weight: 500;
            opacity: 0.85;
            padding: 0.25rem 0;
            list-style: none;
        }
        .vs-qp-all > summary::-webkit-details-marker { display: none; }
        .vs-qp-all > summary::before {
            content: "▸";
            display: inline-block;
            width: 1rem;
            transition: transform 0.15s ease;
        }
        .vs-qp-all[open] > summary::before { transform: rotate(90deg); }
        .vs-qp-q {
            padding: 0.2rem 0;
            border-top: 1px solid color-mix(in srgb, currentColor 8%, transparent);
        }
        .vs-qp-current-wrap > .vs-qp-q { border-top: none; }
        .vs-qp-q > summary {
            cursor: pointer;
            display: flex;
            align-items: baseline;
            gap: 0.5rem;
            padding: 0.3rem 0;
            list-style: none;
        }
        .vs-qp-q > summary::-webkit-details-marker { display: none; }
        .vs-qp-q > summary::before {
            content: "▸";
            display: inline-block;
            width: 0.85rem;
            opacity: 0.45;
            transition: transform 0.15s ease;
            font-size: 0.8rem;
        }
        .vs-qp-q[open] > summary::before { transform: rotate(90deg); }
        .vs-qp-q.is-empty > summary { cursor: default; }
        .vs-qp-q.is-empty > summary::before { visibility: hidden; }
        .vs-qp-marker {
            width: 1rem;
            text-align: center;
            opacity: 0.85;
        }
        .vs-qp-q.is-done .vs-qp-marker { color: #16a34a; }
        .vs-qp-q.is-current .vs-qp-marker { color: #2563eb; }
        .vs-qp-q-title {
            flex: 1 1 auto;
            font-weight: 500;
        }
        .vs-qp-q.is-done .vs-qp-q-title {
            text-decoration: line-through;
            opacity: 0.55;
            font-weight: 400;
        }
        .vs-qp-q.is-current .vs-qp-q-title { font-weight: 600; }
        .vs-qp-q-meta {
            font-size: 0.75rem;
            opacity: 0.6;
            font-style: italic;
            white-space: nowrap;
        }
        .vs-qp-comps {
            list-style: none;
            margin: 0.15rem 0 0.45rem 1.85rem;
            padding: 0;
        }
        .vs-qp-comp {
            font-size: 0.85rem;
            padding: 0.1rem 0;
            line-height: 1.35;
        }
        .vs-qp-comp.is-done {
            text-decoration: line-through;
            opacity: 0.55;
        }
        .vs-qp-comp.is-current {
            font-weight: 600;
            color: #2563eb;
        }
        .vs-qp-value {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.8rem;
            opacity: 0.75;
            margin-left: 0.3rem;
        }
        .vs-qp-empty {
            font-size: 0.82rem;
            opacity: 0.55;
            margin: 0.1rem 0 0.45rem 1.85rem;
        }

        /* ---------- question plan side panel ----------
           Compact side variant rendered in the right column next to the chat,
           mirroring the router-leaning panel layout. Always shows the full
           list; answered items stay visible with a green check. The current
           question is expanded inline with its sub-components. */
        /* Right-side column holding the question plan: make it a flex column
           and push the panel to the bottom so it sits near the chat input
           (Streamlit columns stretch to match heights in a horizontal block,
           so the right column is as tall as the chat — flex-end aligns the
           panel against the bottom of that height). */
        [data-testid="stColumn"]:has(.vs-qp-side) > div[data-testid="stVerticalBlock"] {
            display: flex;
            flex-direction: column;
            justify-content: flex-end;
            min-height: 100%;
        }
        [data-testid="stColumn"]:has(.vs-qp-side)
            > div[data-testid="stVerticalBlock"]
            > [data-testid="stElementContainer"]:has(> .vs-qp-side) {
            margin-top: auto;
        }
        .vs-qp-side {
            font-size: 0.92em;
            position: sticky;
            bottom: 1rem;
            max-height: calc(100vh - 8rem);
            overflow-y: auto;
            padding: 0.6rem 0.7rem;
            border: 1px solid color-mix(in srgb, currentColor 12%, transparent);
            border-radius: 0.55rem;
            background: color-mix(in srgb, currentColor 3%, transparent);
            backdrop-filter: blur(6px);
        }
        .vs-qp-side-title {
            font-size: 0.95em;
            font-weight: 600;
            color: #4b5563;
            margin-bottom: 0.3em;
        }
        .vs-qp-side-counter {
            font-size: 0.86em;
            color: #6b7280;
            margin-bottom: 0.4em;
        }
        .vs-qp-side-bar {
            background: #e5e7eb;
            border-radius: 3px;
            height: 6px;
            overflow: hidden;
            margin-bottom: 0.6em;
        }
        .vs-qp-side-bar > div {
            background: #16a34a;
            height: 100%;
            transition: width 0.25s ease;
        }
        .vs-qp-side-list {
            display: flex;
            flex-direction: column;
            gap: 0.25em;
        }
        .vs-qp-side-item {
            display: flex;
            gap: 0.5em;
            align-items: baseline;
            font-size: 0.92em;
            line-height: 1.35;
            color: #374151;
        }
        .vs-qp-side-item.is-done {
            color: #9ca3af;
            text-decoration: line-through;
        }
        .vs-qp-side-item.is-current {
            color: #1f2937;
            font-weight: 600;
            font-size: 0.98em;
        }
        .vs-qp-side-marker {
            width: 0.95em;
            flex: 0 0 auto;
            text-align: center;
        }
        .vs-qp-side-mark-done { color: #16a34a; }
        .vs-qp-side-mark-current { color: #2563eb; }
        .vs-qp-side-mark-pending { color: #9ca3af; }
        .vs-qp-side-label {
            flex: 1 1 auto;
            min-width: 0;
            overflow-wrap: anywhere;
        }
        .vs-qp-side-pref {
            flex: 0 0 auto;
            margin-left: 0.4em;
            font-size: 0.72em;
            font-style: italic;
            color: #6b7280;
            white-space: nowrap;
            text-transform: lowercase;
            letter-spacing: 0.02em;
        }
        .vs-qp-side-item.is-done .vs-qp-side-pref { color: #b5b9c0; }
        .vs-qp-side-item.is-current .vs-qp-side-pref { color: #4b5563; }
        .vs-qp-side-subs {
            margin: 0.15em 0 0.35em 1.6em;
            padding-left: 0.4em;
            border-left: 2px solid color-mix(in srgb, #2563eb 35%, transparent);
            display: flex;
            flex-direction: column;
            gap: 0.18em;
        }
        .vs-qp-side-sub {
            display: flex;
            gap: 0.45em;
            align-items: baseline;
            font-size: 0.86em;
            line-height: 1.3;
            color: #4b5563;
            font-weight: 400;
        }
        .vs-qp-side-sub.is-done {
            color: #9ca3af;
            text-decoration: line-through;
        }
        .vs-qp-side-sub.is-current {
            color: #1f2937;
            font-weight: 600;
        }
        .vs-qp-side-val {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            margin-left: 0.3em;
            color: #6b7280;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _request_chat_input_focus() -> None:
    st.session_state[_CHAT_INPUT_FOCUS_FLAG] = True


def _queue_prompt(prompt: str) -> None:
    st.session_state["turn_in_flight"] = True
    st.session_state["pending_prompt"] = prompt


def _render_decomposition_panel(entries: list[Any]) -> None:
    """Collapsible plan of all field-acquisition questions.

    Renders three zones:

    1. an always-visible header with a progress bar and "X of Y answered" counter;
    2. an always-visible "current question" block when the planner is awaiting a
       user answer, so the active question stays in view even when the full list
       is collapsed;
    3. a collapsible ``<details>`` containing every question (including ones the
       planner has not yet decomposed). Each question is itself a ``<details>``
       so its sub-questions can be toggled independently.

    Renders nothing when ``entries`` is empty (no profile chosen yet, planner
    has not bootstrapped), so the chat keeps a clean baseline.
    """
    if not entries:
        return

    total = len(entries)
    answered_count = sum(1 for entry in entries if entry.answered)
    remaining = total - answered_count
    pct = (answered_count / total * 100.0) if total else 0.0

    current_entry = next((entry for entry in entries if entry.is_current), None)

    html_parts: list[str] = [
        '<div class="vs-question-plan">',
        '<div class="vs-qp-header">',
        '<span class="vs-qp-title">Question plan</span>',
        f'<span class="vs-qp-counter">{answered_count} of {total} answered</span>',
        "</div>",
        f'<div class="vs-qp-bar"><div style="width:{pct:.1f}%"></div></div>',
    ]

    if current_entry is not None:
        html_parts.append(
            '<div class="vs-qp-current-wrap">'
            '<div class="vs-qp-current-label">Current question</div>'
            f"{_render_question_entry(current_entry, expanded=True)}"
            "</div>"
        )

    summary_label = (
        f"Show all questions ({remaining} remaining of {total})"
        if remaining
        else f"Show all questions ({total} answered)"
    )
    html_parts.append('<details class="vs-qp-all">')
    html_parts.append(f"<summary>{html.escape(summary_label)}</summary>")
    for entry in entries:
        html_parts.append(_render_question_entry(entry, expanded=entry.is_current))
    html_parts.append("</details>")
    html_parts.append("</div>")

    st.markdown("".join(html_parts), unsafe_allow_html=True)


def _render_question_entry(entry: Any, *, expanded: bool) -> str:
    """Render a single question as a ``<details>`` block (with sub-questions)."""
    pref = " → ".join(entry.source_preference) if entry.source_preference else "USER"
    title = html.escape(str(entry.title))
    path = html.escape(str(entry.path))
    component_count = len(entry.components)
    done_count = sum(1 for component in entry.components if component.answered)

    if entry.answered:
        marker = "✓"
    elif entry.is_current:
        marker = "●"
    else:
        marker = "☐"

    classes = ["vs-qp-q"]
    if entry.is_current:
        classes.append("is-current")
    if entry.answered:
        classes.append("is-done")
    if not entry.components:
        classes.append("is-empty")
    cls = " ".join(classes)

    # Force the current question open even when the caller passes expanded=False,
    # so the user can see which sub-question they're being asked.
    open_attr = " open" if expanded or entry.is_current else ""

    progress_label = ""
    if component_count:
        progress_label = f" ({done_count}/{component_count})"

    summary = (
        '<summary title="' + path + '">'
        f'<span class="vs-qp-marker">{marker}</span>'
        f'<span class="vs-qp-q-title">{title}</span>'
        f'<span class="vs-qp-q-meta">{html.escape(pref)}{html.escape(progress_label)}</span>'
        "</summary>"
    )
    body = _render_components_block(entry)
    return f'<details class="{cls}"{open_attr}>{summary}{body}</details>'


def _render_components_block(entry: Any) -> str:
    """Render the body of a question entry (sub-questions or aggregate value)."""
    if not entry.components:
        if entry.aggregate_value is not None:
            value = html.escape(format(entry.aggregate_value, "g"))
            return f'<div class="vs-qp-empty">Value recorded: <code>{value}</code></div>'
        return '<div class="vs-qp-empty">No sub-questions generated yet.</div>'

    rows: list[str] = []
    for component in entry.components:
        marker = "✓" if component.answered else "☐"
        label = html.escape(str(component.label))
        value_part = ""
        if component.answered and component.value is not None:
            value_part = (
                f' <span class="vs-qp-value">— {html.escape(format(component.value, "g"))}</span>'
            )
        item_classes = ["vs-qp-comp"]
        if component.answered:
            item_classes.append("is-done")
        if entry.is_current and entry.current_component_key == component.key:
            item_classes.append("is-current")
        rows.append(f'<li class="{" ".join(item_classes)}">{marker} {label}{value_part}</li>')
    return f'<ul class="vs-qp-comps">{"".join(rows)}</ul>'


def _render_suggested_answers(conversation_id: UUID, options: list[str]) -> None:
    unique_options = list(dict.fromkeys(option.strip() for option in options if option.strip()))
    if not unique_options:
        return

    st.markdown(
        '<div class="vs-suggested-answers-label">Suggested answers</div>',
        unsafe_allow_html=True,
    )
    for row_start in range(0, len(unique_options), 2):
        row_options = unique_options[row_start : row_start + 2]
        columns = st.columns(len(row_options), gap="small")
        for column, option in zip(columns, row_options, strict=True):
            with column:
                if st.button(
                    option,
                    key=(
                        f"suggested_answer_{conversation_id}_{row_start}_"
                        f"{blake2s(option.encode(), digest_size=6).hexdigest()}"
                    ),
                    use_container_width=True,
                ):
                    _queue_prompt(option)
                    st.rerun()


def _render_question_plan_side_panel(entries: list[Any]) -> None:
    """Right-side compact view of the planner's question plan.

    Mirrors the router-leaning panel layout: title, progress, then a flat list
    of every question. Answered items remain visible with a green checkmark —
    nothing is pruned as the planner progresses.
    """
    if not entries:
        return

    total = len(entries)
    answered = sum(1 for entry in entries if entry.answered)
    pct = (answered / total * 100.0) if total else 0.0

    parts: list[str] = [
        '<div class="vs-qp-side">',
        '<div class="vs-qp-side-title">Question plan</div>',
        f'<div class="vs-qp-side-counter">{answered} of {total} answered</div>',
        f'<div class="vs-qp-side-bar"><div style="width:{pct:.1f}%"></div></div>',
        '<div class="vs-qp-side-list">',
    ]

    for entry in entries:
        if entry.answered:
            marker = "✓"
            marker_cls = "vs-qp-side-mark-done"
            item_cls = "vs-qp-side-item is-done"
        elif entry.is_current:
            marker = "●"
            marker_cls = "vs-qp-side-mark-current"
            item_cls = "vs-qp-side-item is-current"
        else:
            marker = "○"
            marker_cls = "vs-qp-side-mark-pending"
            item_cls = "vs-qp-side-item"

        label = html.escape(str(entry.title))
        path_attr = html.escape(str(entry.path))
        pref = " → ".join(entry.source_preference) if entry.source_preference else "USER"
        pref_html = f'<span class="vs-qp-side-pref">{html.escape(pref.lower())}</span>'
        parts.append(
            f'<div class="{item_cls}" title="{path_attr}">'
            f'<span class="vs-qp-side-marker {marker_cls}">{marker}</span>'
            f'<span class="vs-qp-side-label">{label}</span>'
            f"{pref_html}"
            "</div>"
        )

        # Expand sub-components only for the current question so the user sees
        # exactly which piece is being asked right now.
        if entry.is_current and entry.components:
            parts.append('<div class="vs-qp-side-subs">')
            for component in entry.components:
                if component.answered:
                    sub_marker = "✓"
                    sub_marker_cls = "vs-qp-side-mark-done"
                    sub_item_cls = "vs-qp-side-sub is-done"
                elif entry.current_component_key == component.key:
                    sub_marker = "●"
                    sub_marker_cls = "vs-qp-side-mark-current"
                    sub_item_cls = "vs-qp-side-sub is-current"
                else:
                    sub_marker = "○"
                    sub_marker_cls = "vs-qp-side-mark-pending"
                    sub_item_cls = "vs-qp-side-sub"
                sub_label = html.escape(str(component.label))
                value_part = ""
                if component.answered and component.value is not None:
                    value_part = (
                        f' <span class="vs-qp-side-val">'
                        f"{html.escape(format(component.value, 'g'))}</span>"
                    )
                parts.append(
                    f'<div class="{sub_item_cls}">'
                    f'<span class="vs-qp-side-marker {sub_marker_cls}">{sub_marker}</span>'
                    f'<span class="vs-qp-side-label">{sub_label}{value_part}</span>'
                    "</div>"
                )
            parts.append("</div>")

    parts.append("</div></div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


# ─── Significant planner events surfaced as top-level chat messages ──────────


_SIGNIFICANT_EVENT_KINDS = {"accepted", "rejected"}


def _coerce_event(ev: Any) -> ResearchEvent | None:
    """Promote legacy ``str`` / loose ``dict`` rows to :class:`ResearchEvent`.

    Persisted meta from before the structured-event refactor stored
    ``list[str]``; the manager's hydrator already promotes those, but
    Streamlit's module cache can hold a stale reference after a hot-reload,
    so we coerce defensively at the render boundary.
    """
    if isinstance(ev, ResearchEvent):
        return ev
    if isinstance(ev, str):
        text = ev.strip()
        return ResearchEvent(kind="info", text=text) if text else None
    if isinstance(ev, dict):
        try:
            return ResearchEvent.model_validate(ev)
        except Exception:  # noqa: BLE001
            text = str(ev.get("text") or "").strip()
            return ResearchEvent(kind="info", text=text) if text else None
    return None


def _significant_planner_events(events: list[Any]) -> list[ResearchEvent]:
    """Filter to the events that deserve their own top-level chat bubble.

    Only ``accepted`` and ``rejected`` (stage-completion markers) surface as
    standalone assistant messages — everything else is internal chatter the
    user shouldn't have to scroll past.
    """
    out: list[ResearchEvent] = []
    for raw in events:
        ev = _coerce_event(raw)
        if ev is None:
            continue
        if ev.kind in _SIGNIFICANT_EVENT_KINDS and ev.field:
            out.append(ev)
    return out


def _format_numeric(value: float | int) -> str:
    """Round to ≤2 decimals; strip trailing zeros."""
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text or "0"


def _format_value_unit(value: float | int | None, unit: str | None) -> str:
    if value is None:
        return "no data"
    number = _format_numeric(value) if isinstance(value, int | float) else str(value)
    if unit:
        return f"{number} {unit}"
    return number


def _truncate_text(s: str, limit: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


_LEADING_EMOJI_RE = re.compile(
    r"^[\U0001F300-\U0001FAFF☀-➿→↪✓✗\s]+",
    flags=re.UNICODE,
)


def _clean_log_line(message: str) -> str:
    """Drop leading emoji / arrows for the in-status log; trim whitespace."""
    if not message:
        return ""
    return _LEADING_EMOJI_RE.sub("", message).strip()


def _render_planner_event_log(events: list[Any]) -> None:
    """Collapsed expander with the full event timeline for one assistant turn."""
    coerced = [e for raw in events if (e := _coerce_event(raw)) is not None]
    if not coerced:
        return
    with st.expander(f"Agent actions ({len(coerced)})", expanded=False):
        for ev in coerced:
            line = _clean_log_line(ev.text) or ev.text
            st.markdown(f"- {line}")


def _render_significant_event_bubble(ev: ResearchEvent) -> None:
    """Render one ``accepted`` / ``rejected`` event as a top-level chat message.

    The bubble looks like a normal assistant reply but its content is the
    found-value verdict: name = value, source link, brief excerpt.
    """
    with st.chat_message("assistant"):
        label = html.escape(ev.field_label or ev.field or "field")
        if ev.kind == "accepted":
            value_text = html.escape(_format_value_unit(ev.value, ev.unit))
            st.markdown(f"✓ **{label}** = {value_text}")
            if ev.source_url:
                domain = html.escape(ev.domain or ev.source_url)
                st.markdown(f"📌 [{domain}]({ev.source_url})")
            if ev.note:
                st.markdown(f"💬 «{html.escape(_truncate_text(ev.note, 240))}»")
        else:  # rejected
            reason = html.escape(ev.rejected_reason or ev.note or "no reliable data")
            st.markdown(f"✗ Couldn't reliably determine **{label}** — _{reason}_")


def _render_router_leaning_panel(distribution: dict[str, int]) -> None:
    """Right-side mini panel showing the routing agent's current self-reported leaning.

    The numbers are the agent's own scores normalized to 100 — not calibrated model
    probabilities. Treat as "where the router is leaning right now", not "confidence".
    """
    st.markdown(
        "<div style='font-size:0.8em;color:#6b7280;margin-bottom:0.3em;'>"
        "Router's current leaning"
        "</div>",
        unsafe_allow_html=True,
    )

    if not distribution:
        st.markdown(
            "<div style='color:#8e8e93;font-size:0.78em;font-style:italic;'>"
            "Awaiting first classification…"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    rows = sorted(distribution.items(), key=lambda kv: -kv[1])
    row_style = "display:flex;justify-content:space-between;font-size:0.76em;color:#374151;"
    track_style = "background:#e5e7eb;border-radius:3px;height:6px;overflow:hidden;"
    fill_style = "background:#5b8def;height:100%;"
    parts: list[str] = []
    for profile, pct in rows:
        display_name = html.escape(profile.replace("_", " "))
        clamped = max(0, min(100, int(pct)))
        parts.append(
            f"<div style='margin-bottom:0.45em;'>"
            f"<div style='{row_style}'>"
            f"<span>{display_name}</span><span>{clamped}%</span>"
            f"</div>"
            f"<div style='{track_style}'>"
            f"<div style='{fill_style}width:{clamped}%;'></div>"
            f"</div>"
            f"</div>"
        )
    st.markdown("".join(parts), unsafe_allow_html=True)


def _maybe_restore_chat_input_focus() -> None:
    if not st.session_state.pop(_CHAT_INPUT_FOCUS_FLAG, False):
        return

    # Bump a nonce so each focus request is a distinct component render.
    # The previous st.html injection ran inline in the main DOM and was
    # deduped across reruns when the markup was identical, so .focus() rarely
    # fired. A components.html iframe re-mounts (and re-executes its <script>)
    # only when its body changes, hence the nonce.
    nonce = st.session_state.get(_CHAT_INPUT_FOCUS_NONCE, 0) + 1
    st.session_state[_CHAT_INPUT_FOCUS_NONCE] = nonce

    # The script runs inside the component iframe; the chat textarea lives in
    # the parent Streamlit document, so we focus it via window.parent.document.
    components.html(
        f"""
        <script>
        // focus-nonce: {nonce}
        const selector = {_CHAT_INPUT_SELECTOR!r};
        const focusChatInput = () => {{
            const doc = window.parent?.document;
            if (!doc) return false;
            const input = doc.querySelector(selector);
            if (!input) return false;
            input.focus();
            const valueLength = input.value?.length ?? 0;
            if (typeof input.setSelectionRange === "function") {{
                input.setSelectionRange(valueLength, valueLength);
            }}
            return doc.activeElement === input;
        }};

        if (!focusChatInput()) {{
            let attempts = 0;
            const timer = window.setInterval(() => {{
                attempts += 1;
                if (focusChatInput() || attempts >= 20) {{
                    window.clearInterval(timer);
                }}
            }}, 100);
        }}
        </script>
        """,
        height=0,
    )


@st.cache_resource
def get_checkpointer_pool():
    """Cache the checkpointer pool across reruns."""
    settings = get_settings()
    return build_checkpointer_pool(settings)


@st.cache_resource
def get_manager(_pool):
    """Cache the conversation manager across reruns."""
    settings = get_settings()
    router = build_router(settings)

    checkpointer = build_checkpointer(_pool)

    graph = build_graph(
        router=router,
        checkpointer=checkpointer,
    )
    planner_graph = build_planner_graph(checkpointer)

    from venturescope.db.repositories import ConversationRepo, PaymentRepo
    from venturescope.paywall import (
        FakeSolanaClient,
        LoggingSolanaClient,
        PaywallService,
        RpcSolanaClient,
    )

    if settings.solana_real:
        raw_client = RpcSolanaClient(rpc_url=settings.solana_rpc_url)
    else:
        raw_client = FakeSolanaClient()

    client = LoggingSolanaClient(raw_client)

    paywall_service = PaywallService(
        client=client,
        repo=PaymentRepo,
        conv_repo=ConversationRepo,
        settings=settings,
        session_factory=SessionLocal,
    )

    return ConversationManager(
        session_factory=SessionLocal,
        graph=graph,
        checkpointer_pool=_pool,
        router=router,
        planner_graph=planner_graph,
        paywall_service=paywall_service,
    )


def check_db() -> bool:
    """Check if the database is available."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def _conversation_creation_dates() -> dict[UUID, datetime]:
    """Fetch creation timestamps for all conversations."""
    out: dict[UUID, datetime] = {}
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT id, created_at FROM conversations"))
            for row in result:
                created = row.created_at
                if isinstance(created, datetime):
                    out[row.id] = created
    except Exception:
        pass
    return out


_BUCKET_TODAY = "Today"
_BUCKET_YESTERDAY = "Yesterday"
_BUCKET_LAST_WEEK = "Previous 7 days"
_BUCKET_EARLIER = "Earlier"
_BUCKET_UNKNOWN = "Unknown date"
_BUCKET_ORDER: tuple[str, ...] = (
    _BUCKET_TODAY,
    _BUCKET_YESTERDAY,
    _BUCKET_LAST_WEEK,
    _BUCKET_EARLIER,
    _BUCKET_UNKNOWN,
)


def _bucket_for(created: datetime | None, now: datetime) -> str:
    if created is None:
        return _BUCKET_UNKNOWN
    today = now.date()
    created_date = created.date()
    delta_days = (today - created_date).days
    if delta_days <= 0:
        return _BUCKET_TODAY
    if delta_days == 1:
        return _BUCKET_YESTERDAY
    if delta_days <= 7:
        return _BUCKET_LAST_WEEK
    return _BUCKET_EARLIER


def _conversation_exists(conv_id: UUID) -> bool:
    """Return True if a conversation row with this id exists in the database."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT 1 FROM conversations WHERE id = :id"), {"id": str(conv_id)}
            ).first()
            return row is not None
    except Exception:
        return False


def _read_conv_from_query() -> UUID | None:
    """Read ?conv=<uuid> from the URL and return it as a UUID, if valid and existing."""
    raw = st.query_params.get("conv")
    if not raw:
        return None
    try:
        candidate = UUID(raw)
    except (ValueError, TypeError):
        return None
    if not _conversation_exists(candidate):
        return None
    return candidate


def _set_active_conversation(conversation_id: UUID) -> None:
    st.session_state["conversation_id"] = conversation_id
    st.session_state.pop("turn_in_flight", None)
    st.session_state.pop("pending_prompt", None)
    st.session_state.pop(_CHAT_INPUT_FOCUS_FLAG, None)
    st.query_params["conv"] = str(conversation_id)


def _clear_active_conversation() -> None:
    st.session_state.pop("conversation_id", None)
    st.session_state.pop("turn_in_flight", None)
    st.session_state.pop("pending_prompt", None)
    st.session_state.pop(_CHAT_INPUT_FOCUS_FLAG, None)
    st.query_params.clear()


def _render_sidebar(manager: ConversationManager) -> None:
    with st.container(key="vs_new_chat"):
        new_chat_clicked = st.button("+ New chat", key="new_chat_btn", use_container_width=True)
    if new_chat_clicked:
        try:
            _set_active_conversation(manager.start_conversation())
        except Exception:
            st.error("Failed to start conversation")
            st.stop()
        # _set_active_conversation clears the focus flag; re-arm it so the
        # fresh conversation lands with the cursor in the chat input.
        _request_chat_input_focus()
        st.rerun()

    view = st.radio(
        "Sidebar view",
        options=("💬 Conversations", "⚙️ Settings"),
        key="sidebar_view",
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "⚙️ Settings":
        from venturescope.ui import render_settings_panel

        render_settings_panel()
        return

    try:
        convs = manager.list_conversations()
    except Exception:
        st.error("Failed to load history")
        return

    if not convs:
        return

    date_map = _conversation_creation_dates()
    now = datetime.now()
    active_id = st.session_state.get("conversation_id")

    st.markdown(_build_conv_list_html(convs, date_map, now, active_id), unsafe_allow_html=True)


def _build_conv_list_html(
    convs: list[Any],
    date_map: dict[UUID, datetime],
    now: datetime,
    active_id: UUID | None,
) -> str:
    """Render the conversation list as a single block of HTML.

    Each row is a plain <a> link to ?conv=<uuid> with a small × link to
    ?delete=<uuid>. Server-side, _handle_pending_actions intercepts
    ?delete=... before any rendering and runs the deletion.
    """
    grouped: dict[str, list[Any]] = {}
    for c in convs:
        bucket = _bucket_for(date_map.get(c.id), now)
        grouped.setdefault(bucket, []).append(c)

    parts: list[str] = ['<div class="vs-conv-list">']
    for bucket in _BUCKET_ORDER:
        items = grouped.get(bucket)
        if not items:
            continue
        parts.append(f'<div class="vs-bucket">{html.escape(bucket)}</div>')
        for c in items:
            title = c.title or "Untitled"
            title_safe = html.escape(title, quote=True)
            cid = str(c.id)
            row_cls = "vs-conv-row is-active" if c.id == active_id else "vs-conv-row"
            parts.append(
                f'<div class="{row_cls}">'
                f'<a class="vs-conv-link" href="?conv={cid}" '
                f'title="{title_safe}" target="_self">{title_safe}</a>'
                f'<a class="vs-conv-del" href="?delete={cid}" '
                f'title="Delete conversation" target="_self" '
                f'aria-label="Delete conversation">&times;</a>'
                f"</div>"
            )
    parts.append("</div>")
    return "".join(parts)


def _handle_pending_actions(manager: ConversationManager) -> None:
    """Handle ?delete=<uuid> from sidebar link clicks before any rendering."""
    delete_raw = st.query_params.get("delete")
    if not delete_raw:
        return
    try:
        delete_id = UUID(delete_raw)
    except (ValueError, TypeError):
        del st.query_params["delete"]
        return
    try:
        manager.delete_conversation(delete_id)
    except Exception:
        pass
    if st.session_state.get("conversation_id") == delete_id:
        _clear_active_conversation()
    if "delete" in st.query_params:
        del st.query_params["delete"]
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="VentureScope")
    configure_logging(get_settings())
    _inject_styles()

    if not check_db():
        st.error("Database is unavailable. Run 'make db-up' and reload the page.")
        st.stop()

    pool = get_checkpointer_pool()
    manager = get_manager(pool)

    _handle_pending_actions(manager)

    # Resolve the active conversation BEFORE rendering the sidebar, so the
    # sidebar can highlight the current row. The URL is the source of truth:
    # clicking an <a href="?conv=<uuid>"> reloads the page (which resets
    # session_state), so we must adopt the URL conv id here — otherwise the
    # sidebar would read an empty session_state and highlight nothing. If the
    # URL carries a valid conv id that differs from session_state, adopt it and
    # clear per-turn scratch state. Otherwise fall back to session_state, then
    # to the latest conversation, then to creating a new one.
    from_url = _read_conv_from_query()
    if from_url is not None and st.session_state.get("conversation_id") != from_url:
        _set_active_conversation(from_url)
    elif "conversation_id" not in st.session_state:
        try:
            latest_id = manager.latest_conversation_id()
            conversation_id = latest_id if latest_id is not None else manager.start_conversation()
            st.session_state["conversation_id"] = conversation_id
            st.query_params["conv"] = str(conversation_id)
        except Exception:
            st.error("Failed to start conversation")
            st.stop()

    conv_id = st.session_state["conversation_id"]
    if st.query_params.get("conv") != str(conv_id):
        st.query_params["conv"] = str(conv_id)

    with st.sidebar:
        _render_sidebar(manager)

    # Main Area
    st.title("VentureScope")

    try:
        history = manager.load_history(conv_id)
    except Exception as e:
        st.error(f"Error loading conversation: {e}")
        st.stop()

    has_user_messages = any(msg.role == "user" for msg in history.messages)

    chat_tab: Any
    data_tab: Any | None
    calculator_tab: Any | None
    if has_user_messages:
        chat_tab, data_tab, calculator_tab = st.tabs(["Chat", "Data", "Calculator"])
    else:
        chat_tab = st.container()
        data_tab = None
        calculator_tab = None

    with chat_tab:
        router_distribution = manager.active_router_distribution(conv_id)
        decomposition_entries = manager.active_decomposition_plan(conv_id)

        has_side_panel = router_distribution is not None or bool(decomposition_entries)
        # ``side_panel_placeholder`` lets the live flow refresh the sidebar
        # (Question plan dots, mostly) as soon as the planner accepts a new
        # parameter — without it the panel only refreshes after the turn
        # finishes and ``st.rerun()`` fires.
        side_panel_placeholder: Any = None
        if has_side_panel:
            chat_col, side_col = st.columns([3, 1], gap="medium")
            with side_col:
                side_panel_placeholder = st.empty()
                with side_panel_placeholder.container():
                    if router_distribution is not None:
                        _render_router_leaning_panel(router_distribution)
                    elif decomposition_entries:
                        _render_question_plan_side_panel(decomposition_entries)
        else:
            chat_col = st.container()

        with chat_col:
            if not history.messages:
                with st.chat_message("assistant"):
                    st.write(SEED_GREETING)

            # Replay loop: significant planner events (accepted / rejected)
            # render as their own top-level assistant chat bubbles ABOVE the
            # turn's final question, so the user can scroll through the
            # conversation and see each "stage passed" as a separate message
            # instead of digging into an expander. The FULL play-by-play
            # (plan steps, decisions, sub-searches, etc.) is kept under a
            # collapsed expander inside the final assistant bubble so the
            # user can still drill in when curious.
            for msg in history.messages:
                if msg.role == "assistant":
                    if msg.planner_events:
                        for ev in _significant_planner_events(msg.planner_events):
                            _render_significant_event_bubble(ev)
                    with st.chat_message("assistant"):
                        st.write(msg.content)
                        if msg.planner_events:
                            _render_planner_event_log(msg.planner_events)
                else:
                    with st.chat_message(msg.role):
                        st.write(msg.content)

            st.markdown(
                f'<div data-testid="history-loaded" data-conversation-id="{conv_id}"></div>',
                unsafe_allow_html=True,
            )

            # Pro: Lever Advisor — появляется после того, как все параметры собраны
            # (разговор finalized). Кнопка пока заглушка под оплату; клик запускает
            # разработанную логику analyze_levers.
            if history.status == "finalized":
                from venturescope.ui.lever_panel import render_lever_advisor_panel

                render_lever_advisor_panel(
                    manager=manager, conversation_id=conv_id, history=history
                )

            turn_in_flight = st.session_state.get("turn_in_flight", False)
            pending_prompt = st.session_state.get("pending_prompt")
            suggested_answers = [] if turn_in_flight else manager.active_suggested_answers(conv_id)

            # Two-phase turn: phase 1 captures the prompt and reruns so that the disabled
            # input renders to the DOM; phase 2 dispatches to the manager and reruns again
            # to render the assistant reply with the input re-enabled. This is required so
            # external observers (e.g. Playwright) can see the disabled state.
            if turn_in_flight and pending_prompt is not None:
                id_key = f"last_client_msg_id_{conv_id}"
                if id_key not in st.session_state:
                    st.session_state[id_key] = uuid4().hex
                client_msg_id = st.session_state[id_key]

                # Optimistically echo the user's just-sent message so it appears
                # immediately, before processing. The history rendered above was
                # loaded at the top of this rerun and predates this message being
                # persisted, so there is no duplication; on the next rerun the
                # persisted copy from history replaces this optimistic bubble.
                with st.chat_message("user"):
                    st.write(pending_prompt)

                # ``bubbles_placeholder`` sits ABOVE the status box and is
                # where each ``accepted`` / ``rejected`` event lands as its
                # own top-level assistant chat message. We re-render the
                # whole placeholder on every significant event — Streamlit
                # placeholders make that cheap.
                bubbles_placeholder = st.empty()
                with st.chat_message("assistant"):
                    progress_status = st.status("Starting…", expanded=True, state="running")
                    with progress_status:
                        progress_bar = st.progress(0.0)
                        log_placeholder = st.empty()

                    log_lines: list[str] = []
                    live_significant: list[ResearchEvent] = []
                    total_steps = max(len(GRAPH_NODE_NAMES), 1)
                    completed_steps = 0
                    # Track whether the live planner/router emitter has spoken
                    # yet so the coarser node-completion callbacks don't clobber
                    # a fresh, informative status label with a generic one.
                    live_event_seen = False

                    def _refresh_bubbles() -> None:
                        if not live_significant:
                            return
                        with bubbles_placeholder.container():
                            for ev in live_significant:
                                _render_significant_event_bubble(ev)

                    def _refresh_side_panel() -> None:
                        # Re-query the planner subgraph for the freshest
                        # question-plan state and repaint the sidebar in
                        # place. Cheap — the manager just reads from the
                        # checkpointer, which the planner updated as part
                        # of accepting the new value.
                        if side_panel_placeholder is None:
                            return
                        try:
                            fresh_entries = manager.active_decomposition_plan(conv_id)
                        except Exception:  # noqa: BLE001 — UI sync is best-effort
                            return
                        with side_panel_placeholder.container():
                            if router_distribution is not None:
                                _render_router_leaning_panel(router_distribution)
                            elif fresh_entries:
                                _render_question_plan_side_panel(fresh_entries)

                    def _on_progress(node_name: str, updates: dict[str, Any]) -> None:
                        # ``on_progress`` fires AFTER each outer node completes,
                        # so by the time we see it the next node has already
                        # started grinding. Only nudge the label when we don't
                        # already have a more specific live message on screen.
                        nonlocal completed_steps
                        completed_steps += 1
                        progress_bar.progress(min(completed_steps / total_steps, 1.0))
                        if not live_event_seen:
                            if node_name == "route_if_needed":
                                if updates.get("detected_profile"):
                                    progress_status.update(
                                        label="Planning next question…", state="running"
                                    )
                                else:
                                    progress_status.update(label="Routing…", state="running")
                            elif node_name == "planner_step":
                                progress_status.update(label="Saving…", state="running")
                        new_lines = _format_progress_log(node_name, updates)
                        if new_lines:
                            log_lines.extend(new_lines)
                            log_placeholder.markdown("\n".join(f"- {line}" for line in log_lines))

                    def _on_planner_event(message: str) -> None:
                        # Drives both the status label and the in-status log.
                        # Significant events also get a chat bubble — but the
                        # log keeps the full play-by-play so the user can see
                        # what the agent is doing right now.
                        nonlocal live_event_seen
                        if not message:
                            return
                        live_event_seen = True
                        clean = _clean_log_line(message)
                        if clean:
                            log_lines.append(clean)
                            log_placeholder.markdown("\n".join(f"- {line}" for line in log_lines))
                            progress_status.update(label=clean, state="running")

                    def _on_planner_structured_event(event: ResearchEvent) -> None:
                        # Significant events (accepted / rejected) surface as
                        # top-level chat bubbles AND trigger a sidebar refresh
                        # so the user sees the question-plan dots flip in real
                        # time. All other event kinds are absorbed by the
                        # status box (via the text channel) and don't bloat
                        # the chat.
                        nonlocal live_event_seen
                        live_event_seen = True
                        if event.kind in _SIGNIFICANT_EVENT_KINDS and event.field:
                            live_significant.append(event)
                            _refresh_bubbles()
                            _refresh_side_panel()

                # Render the disabled input AFTER the status block so the page
                # shows messages → status → input top-to-bottom while the long-
                # running call below is in flight.
                st.chat_input("Your message", disabled=True, key="chat_input")

                try:
                    manager.handle_user_message(
                        conversation_id=conv_id,
                        text=pending_prompt,
                        client_message_id=client_msg_id,
                        on_progress=_on_progress,
                        on_planner_event=_on_planner_event,
                        on_planner_structured_event=_on_planner_structured_event,
                    )
                    # Keep the status box expanded so the user can review the
                    # work the agent did (web searches, decisions) even after
                    # the turn completes.
                    progress_status.update(label="Done", state="complete", expanded=True)
                except TurnInProgressError:
                    progress_status.update(label="Still working…", state="running")
                    st.warning("The previous response is still being prepared...")
                except ManagerError as e:
                    progress_status.update(label="Failed", state="error", expanded=True)
                    st.error(f"Error: {e}. Please try again.")
                finally:
                    st.session_state.pop(id_key, None)
                    st.session_state["turn_in_flight"] = False
                    st.session_state.pop("pending_prompt", None)
                    _request_chat_input_focus()
                    st.rerun()
            else:
                _render_suggested_answers(conv_id, suggested_answers)
                prompt = st.chat_input("Your message", disabled=False, key="chat_input")
                _maybe_restore_chat_input_focus()
                if prompt:
                    _queue_prompt(prompt)
                    st.rerun()

    if data_tab is not None:
        with data_tab:
            from venturescope.ui import render_data_panel

            render_data_panel(manager=manager, conversation_id=conv_id)

    if calculator_tab is not None:
        with calculator_tab:
            from venturescope.ui import render_calculator_panel

            render_calculator_panel(
                manager=manager,
                conversation_id=conv_id,
                paywall_service=manager._paywall_service,
            )


if __name__ == "__main__":
    main()
