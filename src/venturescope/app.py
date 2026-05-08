"""VentureScope Streamlit app."""

from datetime import datetime
from hashlib import blake2s
from typing import Any
from uuid import UUID, uuid4

import streamlit as st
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

_CHAT_INPUT_FOCUS_FLAG = "restore_chat_input_focus"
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


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        div[data-testid="stButton"] > button {
            min-height: 2.5rem;
            height: auto;
            white-space: normal;
            text-align: left;
            justify-content: flex-start;
            border-radius: 0.5rem;
        }

        section[data-testid="stSidebar"] [data-testid="stButton"] > button {
            background: transparent;
            border: 1px solid transparent;
            font-weight: 500;
            padding: 0.4rem 0.65rem;
            line-height: 1.25;
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
            background: rgba(49, 51, 63, 0.06);
            border-color: transparent;
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {
            background: rgba(255, 75, 75, 0.10);
            color: #ff4b4b;
            border-color: rgba(255, 75, 75, 0.25);
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"]:hover {
            background: rgba(255, 75, 75, 0.14);
        }

        .vs-new-chat-btn div[data-testid="stButton"] > button {
            background: rgba(49, 51, 63, 0.04);
            border: 1px solid rgba(49, 51, 63, 0.12);
            font-weight: 600;
            text-align: center;
            justify-content: center;
            min-height: 2.4rem;
        }
        .vs-new-chat-btn div[data-testid="stButton"] > button:hover {
            background: rgba(49, 51, 63, 0.08);
        }

        .vs-bucket-label {
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-size: 0.7rem;
            font-weight: 600;
            color: rgba(49, 51, 63, 0.50);
            margin: 0.9rem 0 0.15rem 0.15rem;
        }
        .vs-conv-date {
            color: rgba(49, 51, 63, 0.50);
            font-size: 0.72rem;
            margin: -0.55rem 0 0.35rem 0.85rem;
            line-height: 1;
        }
        .vs-conv-date.active {
            color: rgba(255, 75, 75, 0.75);
        }

        .vs-delete-btn div[data-testid="stButton"] > button {
            min-height: 2.5rem;
            text-align: center;
            justify-content: center;
            padding: 0;
            color: rgba(49, 51, 63, 0.30);
            border: 1px solid transparent;
            background: transparent;
            font-size: 1.1rem;
            line-height: 1;
        }
        .vs-delete-btn div[data-testid="stButton"] > button:hover {
            color: #e03c3c;
            background: rgba(224, 60, 60, 0.07);
        }

        .vs-suggested-answers-label {
            color: rgba(49, 51, 63, 0.68);
            font-size: 0.875rem;
            font-weight: 600;
            margin: 0.75rem 0 0.35rem;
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


def _maybe_restore_chat_input_focus() -> None:
    if not st.session_state.pop(_CHAT_INPUT_FOCUS_FLAG, False):
        return

    st.html(
        f"""
        <script>
        const selector = {_CHAT_INPUT_SELECTOR!r};
        const focusChatInput = () => {{
            const root = window.parent?.document ?? document;
            const input = root.querySelector(selector);
            if (!input) return false;
            input.focus();
            const valueLength = input.value?.length ?? 0;
            if (typeof input.setSelectionRange === "function") {{
                input.setSelectionRange(valueLength, valueLength);
            }}
            return root.activeElement === input;
        }};

        if (!focusChatInput()) {{
            let attempts = 0;
            const timer = window.setInterval(() => {{
                attempts += 1;
                if (focusChatInput() || attempts >= 20) {{
                    window.clearInterval(timer);
                }}
            }}, 100);
        }};
        </script>
        """,
        unsafe_allow_javascript=True,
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

    return ConversationManager(
        session_factory=SessionLocal,
        graph=graph,
        checkpointer_pool=_pool,
        router=router,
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


def _relative_date_label(created: datetime | None, now: datetime) -> str:
    if created is None:
        return "—"
    today = now.date()
    created_date = created.date()
    delta_days = (today - created_date).days
    if delta_days <= 0:
        return created.strftime("%H:%M")
    if delta_days == 1:
        return "Yesterday " + created.strftime("%H:%M")
    if delta_days <= 7:
        return created.strftime("%a %H:%M")
    if created.year == now.year:
        return created.strftime("%b %-d")
    return created.strftime("%b %-d, %Y")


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
    st.markdown('<div class="vs-new-chat-btn">', unsafe_allow_html=True)
    new_chat_clicked = st.button("+ New chat", key="new_chat_btn", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    if new_chat_clicked:
        try:
            _set_active_conversation(manager.start_conversation())
        except Exception:
            st.error("Failed to start conversation")
            st.stop()
        st.rerun()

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

    grouped: dict[str, list[Any]] = {}
    for c in convs:
        bucket = _bucket_for(date_map.get(c.id), now)
        grouped.setdefault(bucket, []).append(c)

    for bucket in _BUCKET_ORDER:
        items = grouped.get(bucket)
        if not items:
            continue
        st.markdown(f'<div class="vs-bucket-label">{bucket}</div>', unsafe_allow_html=True)
        for c in items:
            _render_conversation_row(
                manager,
                conversation=c,
                created_at=date_map.get(c.id),
                now=now,
                is_active=(c.id == active_id),
            )


def _render_conversation_row(
    manager: ConversationManager,
    *,
    conversation: Any,
    created_at: datetime | None,
    now: datetime,
    is_active: bool,
) -> None:
    title = conversation.title or "Untitled"
    title_col, delete_col = st.columns([0.85, 0.15], gap="small")
    with title_col:
        clicked = st.button(
            title,
            key=f"conv_btn_{conversation.id}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        )
        date_class = "vs-conv-date active" if is_active else "vs-conv-date"
        st.markdown(
            f'<div class="{date_class}">{_relative_date_label(created_at, now)}</div>',
            unsafe_allow_html=True,
        )
        if clicked:
            _set_active_conversation(conversation.id)
            st.rerun()
    with delete_col:
        st.markdown('<div class="vs-delete-btn">', unsafe_allow_html=True)
        delete_clicked = st.button(
            "×",
            key=f"delete_conv_btn_{conversation.id}",
            use_container_width=True,
            help="Delete conversation",
        )
        st.markdown("</div>", unsafe_allow_html=True)
        if delete_clicked:
            manager.delete_conversation(conversation.id)
            if st.session_state.get("conversation_id") == conversation.id:
                _clear_active_conversation()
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

    with st.sidebar:
        _render_sidebar(manager)

    # Main Area
    st.title("VentureScope")

    # Reload-safe conversation resolution: prefer URL param (survives full reload)
    # over session_state, then load the latest conversation before creating one.
    if "conversation_id" not in st.session_state:
        from_url = _read_conv_from_query()
        if from_url is not None:
            st.session_state["conversation_id"] = from_url
        else:
            try:
                latest_id = manager.latest_conversation_id()
                conversation_id = (
                    latest_id if latest_id is not None else manager.start_conversation()
                )
                st.session_state["conversation_id"] = conversation_id
                st.query_params["conv"] = str(conversation_id)
            except Exception:
                st.error("Failed to start conversation")
                st.stop()

    conv_id = st.session_state["conversation_id"]
    if st.query_params.get("conv") != str(conv_id):
        st.query_params["conv"] = str(conv_id)

    try:
        history = manager.load_history(conv_id)
    except Exception as e:
        st.error(f"Error loading conversation: {e}")
        st.stop()

    has_user_messages = any(msg.role == "user" for msg in history.messages)

    chat_tab: Any
    calculator_tab: Any | None
    if has_user_messages:
        chat_tab, calculator_tab = st.tabs(["Chat", "Calculator"])
    else:
        chat_tab = st.container()
        calculator_tab = None

    with chat_tab:
        if not history.messages:
            with st.chat_message("assistant"):
                st.write(SEED_GREETING)

        for msg in history.messages:
            with st.chat_message(msg.role):
                st.write(msg.content)

        st.markdown(
            f'<div data-testid="history-loaded" data-conversation-id="{conv_id}"></div>',
            unsafe_allow_html=True,
        )

        turn_in_flight = st.session_state.get("turn_in_flight", False)
        pending_prompt = st.session_state.get("pending_prompt")
        suggested_answers = [] if turn_in_flight else manager.active_suggested_answers(conv_id)

        # Two-phase turn: phase 1 captures the prompt and reruns so that the disabled
        # input renders to the DOM; phase 2 dispatches to the manager and reruns again
        # to render the assistant reply with the input re-enabled. This is required so
        # external observers (e.g. Playwright) can see the disabled state.
        if turn_in_flight and pending_prompt is not None:
            st.chat_input("Your message", disabled=True, key="chat_input")
            id_key = f"last_client_msg_id_{conv_id}"
            if id_key not in st.session_state:
                st.session_state[id_key] = uuid4().hex
            client_msg_id = st.session_state[id_key]

            with st.chat_message("assistant"):
                progress_status = st.status(
                    "Working on your request…", expanded=True, state="running"
                )
                with progress_status:
                    progress_bar = st.progress(0.0)
                    log_placeholder = st.empty()

                log_lines: list[str] = []
                total_steps = max(len(GRAPH_NODE_NAMES), 1)
                completed_steps = 0

                def _on_progress(node_name: str, updates: dict[str, Any]) -> None:
                    nonlocal completed_steps
                    label = _TURN_NODE_LABELS.get(node_name, node_name)
                    progress_status.update(label=label, state="running")
                    completed_steps += 1
                    progress_bar.progress(min(completed_steps / total_steps, 1.0))
                    new_lines = _format_progress_log(node_name, updates)
                    if new_lines:
                        log_lines.extend(new_lines)
                        log_placeholder.markdown("\n".join(f"- {line}" for line in log_lines))

            try:
                manager.handle_user_message(
                    conversation_id=conv_id,
                    text=pending_prompt,
                    client_message_id=client_msg_id,
                    on_progress=_on_progress,
                )
                progress_status.update(label="Done", state="complete", expanded=False)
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

    if calculator_tab is not None:
        with calculator_tab:
            from venturescope.ui import render_calculator_panel

            render_calculator_panel(manager=manager, conversation_id=conv_id)


if __name__ == "__main__":
    main()
