"""ConversationManager: transactional façade over DB + LangGraph.

Responsibilities:

* Create conversations and list recent ones from the ``public`` schema.
* Handle a single user turn idempotently: persist the user message, release
  the SQLAlchemy session, invoke the checkpointer-backed graph, then persist
  the assistant reply + optional snapshot and update statuses.
* Preserve the plan's ownership boundaries: graph-owned fields (detected
  profile, current question index, profile questions, prior schema, routing
  result) live in the LangGraph checkpointer; only durable conversation state
  (conversations, messages, schema snapshots) is written to SQL.
* Keep user content out of logs. Only structural identifiers and statuses are
  ever emitted.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy.orm import Session

from venturescope.contracts import BusinessDocument
from venturescope.conversation.graph import (
    CompiledConversationGraph,
    ProgressCallback,
    run_turn,
)
from venturescope.conversation.router_adapter import ConversationRouter
from venturescope.db.models import Conversation, Message, SchemaSnapshot
from venturescope.db.repositories import (
    ConversationRepo,
    MessageRepo,
    SnapshotRepo,
)
from venturescope.llm.context import conversation_id_scope
from venturescope.llm.errors import LLMTimeoutError
from venturescope.observability.logging import get_logger
from venturescope.planner import planner_thread_id
from venturescope.search.events import ResearchEvent

SEED_GREETING = "Describe your business idea in plain words."
ERROR_BANNER_TEMPLATE = "An error occurred: {detail}. Please try again."

logger = get_logger(__name__)
# Structured logs use ``logger.bind(**fields).info(event)`` (equivalent to the prior
# stdlib ``logger.info("event", extra={...})`` form) so payload fields are preserved.


class SessionFactory(Protocol):
    """Callable returning a new :class:`Session` (e.g. ``SessionLocal``)."""

    def __call__(self) -> Session: ...


class ManagerError(Exception):
    """Raised to the UI when a turn failed hard and needs user-visible feedback."""


class TurnInProgressError(Exception):
    """Raised when a new submit races a still-processing previous turn."""


@dataclass(frozen=True)
class AssistantReply:
    content: str
    turn_status: str
    finalized: bool
    detected_profile: str | None
    snapshot_id: UUID | None


@dataclass(frozen=True)
class MessageView:
    id: UUID
    role: str
    content: str
    seq: int
    turn_status: str | None
    planner_events: list[ResearchEvent] | None = None


@dataclass(frozen=True)
class ConversationView:
    id: UUID
    title: str | None
    status: str
    detected_profile: str | None
    messages: list[MessageView]
    latest_schema: dict[str, Any] | None


@dataclass(frozen=True)
class DecompositionComponent:
    key: str
    label: str
    answered: bool
    value: float | None


@dataclass(frozen=True)
class DecompositionEntry:
    """One composite parameter and its 2-3 LLM-generated sub-questions.

    Sub-questions are populated lazily by the planner — ``components`` is
    empty until the LLM has produced a decomposition for ``path``. The entry
    is still surfaced so the UI can render the full question plan, including
    fields that have not been decomposed yet.
    """

    path: str
    title: str
    source_preference: list[str]
    components: list[DecompositionComponent]
    answered: bool = False
    is_current: bool = False
    current_component_key: str | None = None
    aggregate_value: float | None = None


class ConversationManager:
    """Façade the UI uses to run conversations."""

    def __init__(
        self,
        session_factory: SessionFactory,
        graph: CompiledConversationGraph,
        checkpointer_pool: Any,
        router: ConversationRouter,
        planner_graph: Any | None = None,
        paywall_service: Any | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._graph = graph
        self._checkpointer_pool = checkpointer_pool
        self._router = router
        self._planner_graph = planner_graph
        self._paywall_service = paywall_service

    # ------------------------------------------------------------------
    # Read-side API
    # ------------------------------------------------------------------

    def start_conversation(self) -> UUID:
        """Create an empty conversation row; do NOT run the graph.

        The UI is expected to render :data:`SEED_GREETING` as a static,
        non-LLM assistant greeting. Old checkpointer threads are intentionally
        preserved (no ``delete_thread`` calls).
        """
        with self._session_factory() as session:
            conversation = ConversationRepo.create(session)
            conversation_id = conversation.id
            session.commit()
        logger.bind(**{"conversation_id": str(conversation_id)}).info("conversation.started")
        return conversation_id

    def list_conversations(self) -> list[ConversationView]:
        with self._session_factory() as session:
            rows = ConversationRepo.list_recent(session)
            return [self._conversation_view(session, row, include_messages=False) for row in rows]

    def latest_conversation_id(self) -> UUID | None:
        with self._session_factory() as session:
            conversation = ConversationRepo.latest(session)
            return conversation.id if conversation is not None else None

    def load_history(self, conversation_id: UUID) -> ConversationView:
        self._maybe_reconcile_late_payment(conversation_id)
        with self._session_factory() as session:
            conversation = ConversationRepo.get(session, conversation_id)
            if conversation is None:
                raise ManagerError(f"Conversation {conversation_id} not found.")
            return self._conversation_view(session, conversation, include_messages=True)

    def latest_business_document(self, conversation_id: UUID) -> BusinessDocument | None:
        """Return the latest SchemaSnapshot as a BusinessDocument, or None if absent."""
        with self._session_factory() as session:
            snapshot = SnapshotRepo.latest(session, conversation_id)
            if snapshot is None:
                return None
            try:
                return BusinessDocument.model_validate(snapshot.business_schema)
            except Exception:
                logger.bind(
                    **{
                        "conversation_id": str(conversation_id),
                        "snapshot_id": str(snapshot.id),
                    }
                ).warning("conversation.snapshot_invalid")
                return None

    def active_decomposition_plan(self, conversation_id: UUID) -> list[DecompositionEntry]:
        """Return the planner's current per-path checklist of 2-3 sub-questions.

        Reads the planner subgraph state for ``static_field_acquisition`` and
        ``dynamic_decompositions``, joins them with the latest BusinessDocument
        leaves, and reports which sub-components are answered. Empty list if the
        planner has not produced any decomposition yet (or if no planner graph
        was wired into the manager).
        """
        if self._planner_graph is None:
            return []
        try:
            snapshot = self._planner_graph.get_state(
                config={"configurable": {"thread_id": planner_thread_id(conversation_id)}}
            )
        except Exception:
            logger.bind(**{"conversation_id": str(conversation_id)}).warning(
                "conversation.decomposition_plan_unavailable"
            )
            return []

        values = dict(snapshot.values) if snapshot is not None and snapshot.values else {}
        static_fa = values.get("static_field_acquisition") or {}
        dynamic = values.get("dynamic_decompositions") or {}
        schema_dict = values.get("schema") or {}
        current_path, current_component = _current_ask_target(values.get("decision"))

        if not static_fa:
            return []

        entries: list[DecompositionEntry] = []
        # Gating questions the planner always asks (region, currency) live outside
        # ``field_acquisition``. Surface them in the same side-panel list so the
        # user sees the full set of questions, not just the field-acquisition ones.
        for gating_path in _GATING_QUESTION_PATHS:
            answered = _string_param_filled(schema_dict, gating_path)
            entries.append(
                DecompositionEntry(
                    path=gating_path,
                    title=_path_title(gating_path),
                    source_preference=["USER"],
                    components=[],
                    answered=answered,
                    is_current=current_path == gating_path,
                    current_component_key=None,
                    aggregate_value=None,
                )
            )
        for path, parent_raw in static_fa.items():
            specs = dynamic.get(path) or []
            parent = parent_raw if isinstance(parent_raw, dict) else {}
            raw_pref = parent.get("source_preference") or []
            source_pref = [str(item) for item in raw_pref if item]
            leaf_components = _leaf_component_map(schema_dict, path)
            components: list[DecompositionComponent] = []
            for spec in specs:
                key = str(spec.get("key", "")).strip()
                label = str(spec.get("label", "")).strip()
                if not key or not label:
                    continue
                value = _component_numeric_value(leaf_components.get(key))
                components.append(
                    DecompositionComponent(
                        key=key,
                        label=label,
                        answered=value is not None,
                        value=value,
                    )
                )
            aggregate_value = _aggregate_numeric_value(schema_dict, path)
            if components:
                answered = all(c.answered for c in components)
            else:
                answered = aggregate_value is not None
            is_current = current_path == path
            entries.append(
                DecompositionEntry(
                    path=path,
                    title=_path_title(path),
                    source_preference=source_pref,
                    components=components,
                    answered=answered,
                    is_current=is_current,
                    current_component_key=current_component if is_current else None,
                    aggregate_value=aggregate_value,
                )
            )
        return entries

    def active_suggested_answers(self, conversation_id: UUID) -> list[str]:
        """Return suggested answers for the currently pending assistant question."""
        try:
            snapshot = self._graph.get_state(
                config={"configurable": {"thread_id": str(conversation_id)}}
            )
        except Exception:
            logger.bind(**{"conversation_id": str(conversation_id)}).warning(
                "conversation.suggested_answers_unavailable"
            )
            return []

        values = dict(snapshot.values)
        if values.get("status") in ("finalized", "failed"):
            return []

        raw_options = values.get("suggested_answers")
        if isinstance(raw_options, list):
            return _clean_suggested_answers(raw_options)

        return []

    def active_router_distribution(self, conversation_id: UUID) -> dict[str, int] | None:
        """Return the routing agent's self-reported leaning while routing is in progress.

        Returns ``None`` when the right-side panel should not render — either routing
        has not started or it has already resolved. Returns an empty dict when routing
        is active but the agent has not yet emitted profile scores (i.e. the panel
        should render a placeholder). Returns a populated ``{profile_name: percent}``
        mapping once at least one ``classify`` tool call has produced a distribution.
        """
        try:
            snapshot = self._graph.get_state(
                config={"configurable": {"thread_id": str(conversation_id)}}
            )
        except Exception:
            logger.bind(**{"conversation_id": str(conversation_id)}).warning(
                "conversation.router_distribution_unavailable"
            )
            return None

        values = dict(snapshot.values)
        if values.get("status") in ("finalized", "failed"):
            return None

        adapter_session = values.get("router_session")
        if adapter_session is None:
            return None

        if hasattr(adapter_session, "model_dump"):
            payload = adapter_session.model_dump(mode="python")
        elif isinstance(adapter_session, dict):
            payload = adapter_session
        else:
            return None

        distribution = _extract_router_distribution(payload)
        if distribution is None:
            return {}
        return distribution

    # ------------------------------------------------------------------
    # Write-side API
    # ------------------------------------------------------------------

    def delete_conversation(self, conversation_id: UUID) -> bool:
        with self._session_factory() as session:
            deleted = ConversationRepo.delete(session, conversation_id)
            session.commit()
        if deleted:
            logger.bind(**{"conversation_id": str(conversation_id)}).info("conversation.deleted")
        return deleted

    def handle_user_message(
        self,
        conversation_id: UUID,
        text: str,
        client_message_id: str,
        on_progress: ProgressCallback | None = None,
        on_planner_event: Callable[[str], None] | None = None,
        on_planner_structured_event: Callable[[ResearchEvent], None] | None = None,
    ) -> AssistantReply:
        with conversation_id_scope(str(conversation_id)):
            user_message_id, is_duplicate = self._persist_user_or_short_circuit(
                conversation_id, text, client_message_id
            )

            if is_duplicate:
                reply = self._cached_assistant_reply_for(conversation_id, user_message_id)
                if reply is not None:
                    return reply
                # Rare: duplicate submit but no assistant yet -> treat as in-flight.
                raise TurnInProgressError("Previous turn is still being prepared; please wait.")

            # Build sparse payload the graph expects. Graph-owned fields are read
            # from the checkpointer via thread_id.
            messages_payload = self._load_messages_payload(conversation_id)
            state_in: dict[str, Any] = {
                "conversation_id": conversation_id,
                "messages": messages_payload,
                "last_user_message": text,
            }

            collected_events: list[ResearchEvent] = []
            seen_event_ids: set[int] = set()

            def _capture_text_event(message: str) -> None:
                if not message:
                    return
                if on_planner_event is not None:
                    on_planner_event(message)

            def _capture_structured_event(event: ResearchEvent) -> None:
                # Identity-dedupe: ``_emit()`` calls both text + structured
                # channels with the same ResearchEvent — without this guard
                # the structured collector would mirror every text emission
                # twice when both callbacks are wired up.
                marker = id(event)
                if marker in seen_event_ids:
                    return
                seen_event_ids.add(marker)
                collected_events.append(event)
                if on_planner_structured_event is not None:
                    on_planner_structured_event(event)

            try:
                state_out = self._invoke_graph(
                    conversation_id,
                    state_in,
                    on_progress=on_progress,
                    on_planner_event=_capture_text_event,
                    on_planner_structured_event=_capture_structured_event,
                )
            except Exception as exc:  # hard failure path
                self._record_hard_failure(conversation_id, user_message_id, exc)
                raise ManagerError(str(exc)) from exc

            return self._finalize_turn(
                conversation_id, user_message_id, state_out, planner_events=collected_events
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _invoke_graph(
        self,
        conversation_id: UUID,
        state_in: dict[str, Any],
        on_progress: ProgressCallback | None = None,
        on_planner_event: Callable[[str], None] | None = None,
        on_planner_structured_event: Callable[[ResearchEvent], None] | None = None,
    ) -> dict[str, Any]:
        thread_id = str(conversation_id)
        kwargs: dict[str, Any] = {
            "thread_id": thread_id,
            "on_progress": on_progress,
            "on_planner_event": on_planner_event,
            "on_planner_structured_event": on_planner_structured_event,
        }
        try:
            return run_turn(self._graph, state_in, **kwargs)
        except LLMTimeoutError:
            logger.bind(**{"conversation_id": thread_id, "error_class": "LLMTimeoutError"}).warning(
                "graph.timeout.retry"
            )
            return run_turn(self._graph, state_in, **kwargs)

    def _persist_user_or_short_circuit(
        self,
        conversation_id: UUID,
        text: str,
        client_message_id: str,
    ) -> tuple[UUID, bool]:
        """Append user message idempotently. Returns ``(message_id, is_duplicate)``.

        Raises :class:`TurnInProgressError` when a *different* prior user
        message is still ``processing``.
        """
        with self._session_factory() as session:
            latest = MessageRepo.latest_user_turn_status(session, conversation_id)
            message = MessageRepo.append_user(
                session, conversation_id, text, client_message_id=client_message_id
            )
            is_duplicate = latest is not None and latest[0] == message.id
            if is_duplicate:
                status = latest[1] if latest is not None else None
                if status == "processing":
                    session.rollback()
                    raise TurnInProgressError("Previous turn is still being prepared; please wait.")
                # status == "complete" or "failed": short-circuit and return.
                session.commit()
                return message.id, True

            # A brand-new user message: if a *different* prior user row is
            # still processing, reject to preserve single-in-flight semantics.
            if latest is not None and latest[0] != message.id and latest[1] == "processing":
                session.rollback()
                raise TurnInProgressError("Previous turn is still being prepared; please wait.")

            message_id = message.id
            session.commit()
            logger.bind(
                **{
                    "conversation_id": str(conversation_id),
                    "message_id": str(message_id),
                    "seq": message.seq,
                    "turn_status": "processing",
                }
            ).info("turn.user_persisted")
            return message_id, False

    def _cached_assistant_reply_for(
        self, conversation_id: UUID, user_message_id: UUID
    ) -> AssistantReply | None:
        with self._session_factory() as session:
            user_msg = session.get(Message, user_message_id)
            if user_msg is None:
                return None
            if user_msg.turn_status != "complete":
                return None
            # Assistant reply is the next seq for this conversation.
            messages = MessageRepo.list_for(session, conversation_id)
            assistant: Message | None = None
            for entry in messages:
                if entry.seq == user_msg.seq + 1 and entry.role == "assistant":
                    assistant = entry
                    break
            if assistant is None:
                return None

            conversation = ConversationRepo.get(session, conversation_id)
            snapshot = SnapshotRepo.latest(session, conversation_id)
            return AssistantReply(
                content=assistant.content,
                turn_status=user_msg.turn_status,
                finalized=(conversation is not None and conversation.status == "finalized"),
                detected_profile=(
                    conversation.detected_profile if conversation is not None else None
                ),
                snapshot_id=(snapshot.id if snapshot is not None else None),
            )

    def _load_messages_payload(self, conversation_id: UUID) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            rows = MessageRepo.list_for(session, conversation_id)
            return [{"role": row.role, "content": row.content, "seq": row.seq} for row in rows]

    def _record_hard_failure(
        self, conversation_id: UUID, user_message_id: UUID, exc: Exception
    ) -> None:
        error_class = type(exc).__name__
        logger.bind(
            **{
                "conversation_id": str(conversation_id),
                "message_id": str(user_message_id),
                "turn_status": "failed",
                "error_class": error_class,
            }
        ).error("turn.hard_failure")
        banner = ERROR_BANNER_TEMPLATE.format(detail=str(exc) or error_class)
        with self._session_factory() as session:
            MessageRepo.mark_turn_status(
                session,
                user_message_id,
                "failed",
                meta_patch={"error": str(exc), "error_class": error_class},
            )
            MessageRepo.append_assistant(session, conversation_id, banner)
            session.commit()

    def _finalize_turn(
        self,
        conversation_id: UUID,
        user_message_id: UUID,
        state_out: dict[str, Any],
        planner_events: list[ResearchEvent] | None = None,
    ) -> AssistantReply:
        assistant_text = state_out.get("assistant_reply") or ""
        detected_profile = state_out.get("detected_profile")
        status_value = state_out.get("status", "active")
        new_schema = state_out.get("new_schema")
        confidence: float | None = state_out.get("detected_profile_confidence")

        snapshot_id: UUID | None = None

        with self._session_factory() as session:
            # Detected profile is written to SQL for list/display; question
            # index is intentionally NOT written (checkpointer owns it).
            if detected_profile is not None:
                ConversationRepo.set_detected_profile(
                    session, conversation_id, detected_profile, confidence
                )

            assistant_meta: dict[str, Any] | None = None
            if planner_events:
                # Persist structured events as JSON-serializable dicts. The
                # legacy ``list[str]`` shape is still readable on hydration
                # (see ``_planner_events_from_meta``) so older messages keep
                # rendering as a bullet list.
                assistant_meta = {
                    "planner_events": [ev.model_dump(mode="json") for ev in planner_events]
                }
            MessageRepo.append_assistant(
                session, conversation_id, assistant_text, meta=assistant_meta
            )

            if isinstance(new_schema, dict) and new_schema:
                prior_snapshot = SnapshotRepo.latest(session, conversation_id)
                prior_schema_json = (
                    prior_snapshot.business_schema if prior_snapshot is not None else None
                )
                if prior_schema_json != new_schema:
                    # Snapshots link to the triggering user message: extraction
                    # is driven by user input, and the user message id is what
                    # repositories and audit queries pivot on.
                    snapshot = SnapshotRepo.create(
                        session, conversation_id, user_message_id, new_schema
                    )
                    snapshot_id = snapshot.id

            turn_status_value = "failed" if status_value == "failed" else "complete"
            MessageRepo.mark_turn_status(session, user_message_id, turn_status_value)

            if status_value == "finalized":
                ConversationRepo.set_status(session, conversation_id, "finalized")
            elif status_value == "failed":
                ConversationRepo.set_status(session, conversation_id, "failed")

            # Set conversation title from first user turn if empty.
            first_user_msg = session.get(Message, user_message_id)
            if first_user_msg is not None and first_user_msg.seq == 0:
                ConversationRepo.set_title_if_empty(
                    session,
                    conversation_id,
                    _title_from_text(first_user_msg.content),
                )

            session.commit()

        logger.bind(
            **{
                "conversation_id": str(conversation_id),
                "message_id": str(user_message_id),
                "turn_status": turn_status_value,
                "error_class": "",
            }
        ).info("turn.complete")

        return AssistantReply(
            content=assistant_text,
            turn_status=turn_status_value,
            finalized=(status_value == "finalized"),
            detected_profile=(
                detected_profile
                if isinstance(detected_profile, str) or detected_profile is None
                else None
            ),
            snapshot_id=snapshot_id,
        )

    def _maybe_reconcile_late_payment(self, conversation_id: UUID) -> None:
        if self._paywall_service is None:
            return
        try:
            with self._session_factory() as session:
                already_unlocked = ConversationRepo.is_unlocked(session, conversation_id)
            if already_unlocked:
                return
            self._paywall_service.reconcile_pending_for(conversation_id)
        except Exception as exc:
            logger.bind(
                **{
                    "conversation_id": str(conversation_id),
                    "error_class": type(exc).__name__,
                }
            ).warning("conversation.paywall_reconcile_failed")

    def _conversation_view(
        self,
        session: Session,
        conversation: Conversation,
        *,
        include_messages: bool,
    ) -> ConversationView:
        messages: list[MessageView] = []
        latest_schema: dict[str, Any] | None = None
        if include_messages:
            rows = MessageRepo.list_for(session, conversation.id)
            messages = [
                MessageView(
                    id=row.id,
                    role=row.role,
                    content=row.content,
                    seq=row.seq,
                    turn_status=row.turn_status,
                    planner_events=_planner_events_from_meta(row.meta),
                )
                for row in rows
            ]
            snapshot: SchemaSnapshot | None = SnapshotRepo.latest(session, conversation.id)
            if snapshot is not None:
                latest_schema = snapshot.business_schema

        return ConversationView(
            id=conversation.id,
            title=conversation.title,
            status=conversation.status,
            detected_profile=conversation.detected_profile,
            messages=messages,
            latest_schema=latest_schema,
        )


def _planner_events_from_meta(meta: dict[str, Any] | None) -> list[ResearchEvent] | None:
    """Hydrate persisted planner events to a list of :class:`ResearchEvent`.

    Backward-compat: legacy messages stored ``list[str]``. We promote those
    to a minimal ``ResearchEvent(kind="info", text=<line>)`` so the renderer
    can treat the whole stream uniformly.
    """
    if not isinstance(meta, dict):
        return None
    events = meta.get("planner_events")
    if not isinstance(events, list):
        return None
    out: list[ResearchEvent] = []
    for item in events:
        if isinstance(item, str):
            text = item.strip()
            if text:
                out.append(ResearchEvent(kind="info", text=text))
        elif isinstance(item, dict):
            try:
                out.append(ResearchEvent.model_validate(item))
            except Exception:  # noqa: BLE001 — malformed legacy row
                text = str(item.get("text") or "").strip()
                if text:
                    out.append(ResearchEvent(kind="info", text=text))
    return out or None


def _title_from_text(text: str, *, max_len: int = 60) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed or "Untitled"
    return collapsed[: max_len - 1].rstrip() + "\u2026"


def _clean_suggested_answers(raw_options: list[Any]) -> list[str]:
    return [option.strip() for option in raw_options if isinstance(option, str) and option.strip()]


def _extract_router_distribution(payload: dict[str, Any]) -> dict[str, int] | None:
    """Pull the router agent's percent distribution out of a session payload.

    During the agent dialog the engine session is dumped onto the adapter via
    ``extra="allow"``, so ``last_distribution`` sits at the top level. During the
    profile-confirmation step the adapter only keeps a summary, with the full
    distribution under ``raw["all_profile_probabilities"]``.
    """
    last = payload.get("last_distribution")
    distribution = _coerce_int_distribution(last)
    if distribution is not None:
        return distribution

    raw = payload.get("raw")
    if isinstance(raw, dict):
        return _coerce_int_distribution(raw.get("all_profile_probabilities"))
    return None


def _coerce_int_distribution(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict) or not value:
        return None
    coerced: dict[str, int] = {}
    for key, raw_value in value.items():
        if not isinstance(key, str):
            return None
        try:
            coerced[key] = int(raw_value)
        except (TypeError, ValueError):
            return None
    return coerced


_GATING_QUESTION_PATHS: tuple[str, ...] = ("core.region", "core.currency")


def _path_title(path: str) -> str:
    """Render a dotted schema path as a short human-readable title."""
    leaf = path.rsplit(".", 1)[-1]
    leaf = leaf.split("[")[0]
    return leaf.replace("_", " ").strip().capitalize() or path


def _string_param_filled(schema_dict: dict[str, Any], path: str) -> bool:
    """True when the Parameter at ``path`` carries a non-empty string ``value``.

    Used for gating fields like ``core.region`` / ``core.currency`` whose values
    are strings, so the numeric ``_aggregate_numeric_value`` helper does not apply.
    """
    import re

    segment_re = re.compile(r"^(?P<name>[a-zA-Z_]\w*)(?:\[(?P<index>\d+)\])?$")
    cursor: Any = schema_dict
    for segment in path.split("."):
        match = segment_re.match(segment)
        if match is None or not isinstance(cursor, dict):
            return False
        cursor = cursor.get(match.group("name"))
        index = match.group("index")
        if index is not None:
            if not isinstance(cursor, list) or int(index) >= len(cursor):
                return False
            cursor = cursor[int(index)]
    if not isinstance(cursor, dict):
        return False
    raw = cursor.get("value")
    return isinstance(raw, str) and bool(raw.strip())


def _leaf_component_map(schema_dict: dict[str, Any], path: str) -> dict[str, dict[str, Any]]:
    """Walk ``schema_dict`` to ``path`` and return its components keyed by name.

    Mirrors the navigation logic in ``planner.acquisition`` but lives here so
    the manager doesn't depend on planner internals for a read-only operation.
    """
    import re

    segment_re = re.compile(r"^(?P<name>[a-zA-Z_]\w*)(?:\[(?P<index>\d+)\])?$")
    cursor: Any = schema_dict
    for segment in path.split("."):
        match = segment_re.match(segment)
        if match is None or not isinstance(cursor, dict):
            return {}
        name = match.group("name")
        cursor = cursor.get(name)
        index = match.group("index")
        if index is not None:
            if not isinstance(cursor, list) or int(index) >= len(cursor):
                return {}
            cursor = cursor[int(index)]
    if not isinstance(cursor, dict):
        return {}
    components = cursor.get("components")
    if not isinstance(components, list):
        return {}
    return {str(c.get("key")): c for c in components if isinstance(c, dict) and c.get("key")}


def _component_numeric_value(payload: dict[str, Any] | None) -> float | None:
    """Extract the scalar numeric ``value`` out of a Parameter-shaped dict.

    Supports two on-the-wire formats (the contract evolved):

    * **flat** (current): ``{"value": 8.0, "status": "FOUND", ...}`` — Parameter
      stores the number directly under ``value``.
    * **nested** (legacy / pre-flatten): ``{"value": {"value": 8.0, ...}, ...}``
      — Parameter wraps a NumericFieldValue under ``value``.

    Anything without a numeric value (``status="MISSING"`` / ``value=None``)
    returns ``None`` so the question-plan UI marks the entry as unanswered.
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("status") == "MISSING":
        return None
    raw = payload.get("value")
    # Nested-Parameter legacy shape: ``{"value": {"value": <num>, ...}}``.
    if isinstance(raw, dict):
        raw = raw.get("value")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _aggregate_numeric_value(schema_dict: dict[str, Any], path: str) -> float | None:
    """Resolve the scalar ``value`` of the Parameter at ``path`` in the schema."""
    import re

    segment_re = re.compile(r"^(?P<name>[a-zA-Z_]\w*)(?:\[(?P<index>\d+)\])?$")
    cursor: Any = schema_dict
    for segment in path.split("."):
        match = segment_re.match(segment)
        if match is None or not isinstance(cursor, dict):
            return None
        cursor = cursor.get(match.group("name"))
        index = match.group("index")
        if index is not None:
            if not isinstance(cursor, list) or int(index) >= len(cursor):
                return None
            cursor = cursor[int(index)]
    if not isinstance(cursor, dict):
        return None
    return _component_numeric_value(cursor)


def _current_ask_target(decision: Any) -> tuple[str | None, str | None]:
    """Return ``(target_field, target_component)`` if planner is awaiting a user answer."""
    if decision is None:
        return None, None
    if isinstance(decision, dict):
        action = decision.get("action")
        target_field = decision.get("target_field")
        target_component = decision.get("target_component")
    else:
        action = getattr(decision, "action", None)
        target_field = getattr(decision, "target_field", None)
        target_component = getattr(decision, "target_component", None)
    if action != "ask_user":
        return None, None
    field_str = str(target_field) if target_field else None
    component_str = str(target_component) if target_component else None
    return field_str, component_str


__all__ = [
    "AssistantReply",
    "ConversationManager",
    "ConversationView",
    "DecompositionComponent",
    "DecompositionEntry",
    "ERROR_BANNER_TEMPLATE",
    "ManagerError",
    "MessageView",
    "SEED_GREETING",
    "SessionFactory",
    "TurnInProgressError",
]
