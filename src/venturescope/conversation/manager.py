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

import logging
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy.orm import Session

from venturescope.conversation.graph import (
    CompiledConversationGraph,
    run_turn,
    suggested_answers_for_question,
)
from venturescope.conversation.router_adapter import ConversationRouter
from venturescope.db.models import Conversation, Message, SchemaSnapshot
from venturescope.db.repositories import (
    ConversationRepo,
    MessageRepo,
    SnapshotRepo,
)
from venturescope.extraction.extractor import BusinessSchemaExtractor
from venturescope.llm.client import LLMClient
from venturescope.llm.errors import LLMTimeoutError
from venturescope.schema.profiles import load_profile

SEED_GREETING = "Describe your business idea in plain words."
ERROR_BANNER_TEMPLATE = "An error occurred: {detail}. Please try again."

logger = logging.getLogger(__name__)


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


@dataclass(frozen=True)
class ConversationView:
    id: UUID
    title: str | None
    status: str
    detected_profile: str | None
    messages: list[MessageView]
    latest_schema: dict[str, Any] | None


class ConversationManager:
    """Façade the UI uses to run conversations."""

    def __init__(
        self,
        session_factory: SessionFactory,
        graph: CompiledConversationGraph,
        checkpointer_pool: Any,
        llm: LLMClient,
        router: ConversationRouter,
        extractor: BusinessSchemaExtractor,
    ) -> None:
        self._session_factory = session_factory
        self._graph = graph
        self._checkpointer_pool = checkpointer_pool
        self._llm = llm
        self._router = router
        self._extractor = extractor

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
        logger.info(
            "conversation.started",
            extra={"conversation_id": str(conversation_id)},
        )
        return conversation_id

    def list_conversations(self) -> list[ConversationView]:
        with self._session_factory() as session:
            rows = ConversationRepo.list_recent(session)
            return [self._conversation_view(session, row, include_messages=False) for row in rows]

    def load_history(self, conversation_id: UUID) -> ConversationView:
        with self._session_factory() as session:
            conversation = ConversationRepo.get(session, conversation_id)
            if conversation is None:
                raise ManagerError(f"Conversation {conversation_id} not found.")
            return self._conversation_view(session, conversation, include_messages=True)

    def active_suggested_answers(self, conversation_id: UUID) -> list[str]:
        """Return suggested answers for the currently pending assistant question."""
        try:
            snapshot = self._graph.get_state(
                config={"configurable": {"thread_id": str(conversation_id)}}
            )
        except Exception:
            logger.warning(
                "conversation.suggested_answers_unavailable",
                extra={"conversation_id": str(conversation_id)},
            )
            return []

        values = dict(snapshot.values)
        if values.get("status") == "finalized":
            return []

        raw_options = values.get("suggested_answers")
        if isinstance(raw_options, list):
            options = _clean_suggested_answers(raw_options)
            if options:
                return options

        detected_profile = values.get("detected_profile")
        if not isinstance(detected_profile, str):
            return []

        profile_questions = values.get("profile_questions")
        current_question_index = values.get("current_question_index")
        if not isinstance(profile_questions, list) or not isinstance(current_question_index, int):
            return []

        active_question_index = current_question_index - 1
        if active_question_index < 0 or active_question_index >= len(profile_questions):
            return []

        field_name = profile_questions[active_question_index]
        if not isinstance(field_name, str):
            return []

        return suggested_answers_for_question(load_profile(detected_profile), field_name)

    # ------------------------------------------------------------------
    # Write-side API
    # ------------------------------------------------------------------

    def handle_user_message(
        self,
        conversation_id: UUID,
        text: str,
        client_message_id: str,
    ) -> AssistantReply:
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

        try:
            state_out = self._invoke_graph(conversation_id, state_in)
        except Exception as exc:  # hard failure path
            self._record_hard_failure(conversation_id, user_message_id, exc)
            raise ManagerError(str(exc)) from exc

        return self._finalize_turn(conversation_id, user_message_id, state_out)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _invoke_graph(self, conversation_id: UUID, state_in: dict[str, Any]) -> dict[str, Any]:
        thread_id = str(conversation_id)
        try:
            return run_turn(self._graph, state_in, thread_id=thread_id)
        except LLMTimeoutError:
            logger.warning(
                "graph.timeout.retry",
                extra={"conversation_id": thread_id, "error_class": "LLMTimeoutError"},
            )
            return run_turn(self._graph, state_in, thread_id=thread_id)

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
            logger.info(
                "turn.user_persisted",
                extra={
                    "conversation_id": str(conversation_id),
                    "message_id": str(message_id),
                    "seq": message.seq,
                    "turn_status": "processing",
                },
            )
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
        logger.error(
            "turn.hard_failure",
            extra={
                "conversation_id": str(conversation_id),
                "message_id": str(user_message_id),
                "turn_status": "failed",
                "error_class": error_class,
            },
        )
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
    ) -> AssistantReply:
        assistant_text = state_out.get("assistant_reply") or ""
        detected_profile = state_out.get("detected_profile")
        status_value = state_out.get("status", "active")
        extraction_error = state_out.get("extraction_error")
        new_schema = state_out.get("new_schema")
        routing_result = state_out.get("routing_result")
        confidence: float | None = None
        if routing_result is not None:
            confidence = getattr(routing_result, "confidence", None)

        snapshot_id: UUID | None = None

        with self._session_factory() as session:
            # Detected profile is written to SQL for list/display; question
            # index is intentionally NOT written (checkpointer owns it).
            if detected_profile is not None:
                ConversationRepo.set_detected_profile(
                    session, conversation_id, detected_profile, confidence
                )

            MessageRepo.append_assistant(session, conversation_id, assistant_text)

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

            meta_patch: dict[str, Any] | None = None
            if extraction_error:
                meta_patch = {"extraction_error": extraction_error}
            MessageRepo.mark_turn_status(
                session, user_message_id, "complete", meta_patch=meta_patch
            )

            if status_value == "finalized":
                ConversationRepo.set_status(session, conversation_id, "finalized")

            # Set conversation title from first user turn if empty.
            first_user_msg = session.get(Message, user_message_id)
            if first_user_msg is not None and first_user_msg.seq == 0:
                ConversationRepo.set_title_if_empty(
                    session,
                    conversation_id,
                    _title_from_text(first_user_msg.content),
                )

            session.commit()

        logger.info(
            "turn.complete",
            extra={
                "conversation_id": str(conversation_id),
                "message_id": str(user_message_id),
                "turn_status": "complete",
                "error_class": ("ExtractionError" if extraction_error else ""),
            },
        )

        return AssistantReply(
            content=assistant_text,
            turn_status="complete",
            finalized=(status_value == "finalized"),
            detected_profile=(
                detected_profile
                if isinstance(detected_profile, str) or detected_profile is None
                else None
            ),
            snapshot_id=snapshot_id,
        )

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


def _title_from_text(text: str, *, max_len: int = 60) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed or "Untitled"
    return collapsed[: max_len - 1].rstrip() + "\u2026"


def _clean_suggested_answers(raw_options: list[Any]) -> list[str]:
    return [option.strip() for option in raw_options if isinstance(option, str) and option.strip()]


__all__ = [
    "AssistantReply",
    "ConversationManager",
    "ConversationView",
    "ERROR_BANNER_TEMPLATE",
    "ManagerError",
    "MessageView",
    "SEED_GREETING",
    "SessionFactory",
    "TurnInProgressError",
]
