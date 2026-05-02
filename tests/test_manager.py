"""Integration tests for :class:`ConversationManager`.

Runs against live Postgres (via ``make db-up && make migrate``) and the real
LangGraph ``PostgresSaver`` checkpointer. LLM and router are stubbed with
``FakeLLMClient`` and a local deterministic conversation router.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from venturescope.config import get_settings
from venturescope.conversation.checkpointer import (
    build_checkpointer,
    build_checkpointer_pool,
    setup_checkpointer,
)
from venturescope.conversation.graph import (
    SOFT_NOTICE_PREFIX,
    build_graph,
)
from venturescope.conversation.manager import (
    ERROR_BANNER_TEMPLATE,
    ConversationManager,
    ManagerError,
    TurnInProgressError,
)
from venturescope.conversation.router_adapter import RouterTurn, RoutingResult
from venturescope.db.engine import SessionLocal, get_engine
from venturescope.db.models import Base, Conversation, Message, SchemaSnapshot
from venturescope.db.repositories import MessageRepo
from venturescope.extraction import BusinessSchemaExtractor, ExtractionError
from venturescope.extraction.models import ExtractionRequest, ExtractionResult
from venturescope.llm.errors import LLMError
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.schema.business import BusinessSchema
from venturescope.schema.profiles import load_profile

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


def _empty_schema() -> dict[str, Any]:
    return BusinessSchema.empty().model_dump()


def _assert_no_cyrillic(text: str) -> None:
    assert text
    assert not _CYRILLIC_RE.search(text), f"Cyrillic leaked into: {text!r}"


@pytest.fixture(scope="module", autouse=True)
def _schema() -> Iterator[None]:
    engine = get_engine()
    Base.metadata.create_all(engine)
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    try:
        setup_checkpointer(pool, settings.langgraph_schema)
    finally:
        pool.close()
    yield


class _StubExtractor:
    """Extractor stub that returns a scripted schema delta or raises."""

    def __init__(
        self,
        *,
        result_schema: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result_schema = result_schema if result_schema is not None else _empty_schema()
        self._error = error
        self.calls: list[ExtractionRequest] = []

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        self.calls.append(request)
        if self._error is not None:
            raise self._error
        return ExtractionResult(
            partial_schema=self._result_schema,
            extraction_notes="ok",
            confidence=1.0,
        )


class _FixedConversationRouter:
    def __init__(self, profile_name: str) -> None:
        self.profile_name = profile_name

    def advance(
        self,
        user_text: str,
        session_payload: dict[str, Any] | None,
    ) -> RouterTurn:
        _ = user_text, session_payload
        return RouterTurn(
            routing_result=RoutingResult(
                profile_name=self.profile_name,
                confidence=1.0,
                rationale=f"fixed router selected {self.profile_name}",
                raw={"name": self.profile_name},
            )
        )


def _wipe_conversation(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        conv = session.get(Conversation, conversation_id)
        if conv is not None:
            session.delete(conv)
            session.commit()


@pytest.fixture
def scrubber() -> Iterator[list[uuid.UUID]]:
    created: list[uuid.UUID] = []
    yield created
    for cid in created:
        _wipe_conversation(cid)


def _build_manager(
    *,
    router_profile: str = "subscription_recurring",
    llm: FakeLLMClient | None = None,
    extractor: _StubExtractor | BusinessSchemaExtractor | None = None,
) -> tuple[ConversationManager, Any]:
    """Build a ConversationManager + return its checkpointer pool for teardown."""
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    checkpointer = build_checkpointer(pool)
    fake_llm = llm if llm is not None else FakeLLMClient()
    chosen_extractor = extractor if extractor is not None else BusinessSchemaExtractor(fake_llm)
    router = _FixedConversationRouter(router_profile)
    graph = build_graph(fake_llm, router, chosen_extractor, checkpointer)
    manager = ConversationManager(
        SessionLocal,
        graph,
        pool,
        fake_llm,
        router,
        chosen_extractor
        if isinstance(chosen_extractor, BusinessSchemaExtractor)
        else BusinessSchemaExtractor(fake_llm),
    )
    return manager, pool


def _messages_for(conversation_id: uuid.UUID) -> list[Message]:
    with SessionLocal() as session:
        return MessageRepo.list_for(session, conversation_id)


def _snapshot_count(conversation_id: uuid.UUID) -> int:
    with SessionLocal() as session:
        return (
            session.query(SchemaSnapshot)
            .filter(SchemaSnapshot.conversation_id == conversation_id)
            .count()
        )


def _turn_text(idx: int) -> str:
    if idx == 1:
        return "Yes, use this profile"
    return f"turn {idx} content"


def test_full_happy_flow(scrubber: list[uuid.UUID]) -> None:
    filled_schema = _empty_schema()
    filled_schema["revenue_streams"][0]["price_per_unit"]["value"] = 49
    filled_schema["revenue_streams"][0]["units_per_month_initial"]["value"] = 100
    filled_schema["customer_dynamics"]["acquisition_cost_per_customer"]["value"] = 120
    filled_schema["customer_dynamics"]["monthly_churn_rate"]["value"] = 0.05
    filled_schema["core"]["opex_salaries_monthly"]["value"] = 9000

    extractor = _StubExtractor(result_schema=filled_schema)
    manager, pool = _build_manager(extractor=extractor)
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        for idx in range(7):
            reply = manager.handle_user_message(
                conversation_id,
                _turn_text(idx),
                client_message_id=f"cmid-{idx}",
            )
            assert reply.turn_status == "complete"
            _assert_no_cyrillic(reply.content)
            if reply.finalized:
                break
        else:
            pytest.fail("conversation should have finalized within 6 turns")

        with SessionLocal() as session:
            conv = session.get(Conversation, conversation_id)
            assert conv is not None
            assert conv.status == "finalized"
            assert conv.detected_profile == "subscription_recurring"
            assert conv.title is not None and conv.title != ""

        msgs = _messages_for(conversation_id)
        user_msgs = [m for m in msgs if m.role == "user"]
        assistant_msgs = [m for m in msgs if m.role == "assistant"]
        assert len(user_msgs) == len(assistant_msgs)
        assert all(m.turn_status == "complete" for m in user_msgs)
    finally:
        pool.close()


def test_idempotent_submit(scrubber: list[uuid.UUID]) -> None:
    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        cmid = "idempotent-cmid-1"
        first = manager.handle_user_message(conversation_id, "I run a SaaS", cmid)
        second = manager.handle_user_message(conversation_id, "I run a SaaS", cmid)

        assert first.content == second.content

        msgs = _messages_for(conversation_id)
        user_rows = [m for m in msgs if m.role == "user" and m.client_message_id == cmid]
        assert len(user_rows) == 1
    finally:
        pool.close()


def test_turn_in_progress_rejected(scrubber: list[uuid.UUID]) -> None:
    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        with SessionLocal() as session:
            MessageRepo.append_user(
                session, conversation_id, "stale in-flight", client_message_id="stale-cmid"
            )
            session.commit()

        with pytest.raises(TurnInProgressError):
            manager.handle_user_message(conversation_id, "new", "new-cmid")
    finally:
        pool.close()


def test_resume_after_reload(scrubber: list[uuid.UUID]) -> None:
    extractor = _StubExtractor(result_schema=_empty_schema())
    manager, pool = _build_manager(extractor=extractor)
    conversation_id: uuid.UUID
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)
        manager.handle_user_message(conversation_id, "A subscription SaaS", "r-cmid-0")
        manager.handle_user_message(conversation_id, "Yes, use this profile", "r-cmid-1")
        manager.handle_user_message(conversation_id, "Small design agencies", "r-cmid-2")
    finally:
        pool.close()

    # Build a FRESH manager with a new pool + compiled graph.
    extractor2 = _StubExtractor(result_schema=_empty_schema())
    manager2, pool2 = _build_manager(extractor=extractor2)
    try:
        history = manager2.load_history(conversation_id)
        assert history.detected_profile == "subscription_recurring"
        assert len([m for m in history.messages if m.role == "user"]) == 3

        reply = manager2.handle_user_message(conversation_id, "$49/month", "r-cmid-3")
        assert reply.turn_status == "complete"
        _assert_no_cyrillic(reply.content)
    finally:
        pool2.close()


def test_resume_after_process_restart(scrubber: list[uuid.UUID]) -> None:
    extractor = _StubExtractor(result_schema=_empty_schema())
    manager, pool = _build_manager(extractor=extractor)
    conversation_id: uuid.UUID
    pre_restart_state: dict[str, Any]
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)
        manager.handle_user_message(conversation_id, "A subscription SaaS", "rs-cmid-0")
        manager.handle_user_message(conversation_id, "Yes, use this profile", "rs-cmid-1")
        manager.handle_user_message(conversation_id, "Design agencies", "rs-cmid-2")
        manager.handle_user_message(conversation_id, "$49/month", "rs-cmid-3")
        snapshot = manager._graph.get_state(  # noqa: SLF001
            config={"configurable": {"thread_id": str(conversation_id)}}
        )
        pre_restart_state = dict(snapshot.values)
    finally:
        pool.close()
        del manager

    extractor2 = _StubExtractor(result_schema=_empty_schema())
    manager2, pool2 = _build_manager(extractor=extractor2)
    try:
        post_snapshot = manager2._graph.get_state(  # noqa: SLF001
            config={"configurable": {"thread_id": str(conversation_id)}}
        )
        post_state = dict(post_snapshot.values)
        assert post_state["detected_profile"] == pre_restart_state["detected_profile"]
        assert post_state["current_question_index"] == pre_restart_state["current_question_index"]
        assert post_state["prior_schema"] == pre_restart_state["prior_schema"]

        reply = manager2.handle_user_message(conversation_id, "Churn is 5%", "rs-cmid-4")
        assert reply.turn_status == "complete"
    finally:
        pool2.close()


def test_extraction_error_soft_retry(scrubber: list[uuid.UUID]) -> None:
    extractor = _StubExtractor(error=ExtractionError("invalid"))
    manager, pool = _build_manager(extractor=extractor)
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)
        manager.handle_user_message(conversation_id, "I run a SaaS", "soft-0")
        manager.handle_user_message(conversation_id, "Yes, use this profile", "soft-1")
        reply = manager.handle_user_message(conversation_id, "maybe twenty dollars?", "soft-2")

        assert reply.turn_status == "complete"
        assert extractor.calls, f"extractor should have been invoked; reply={reply.content!r}"
        assert reply.content.startswith(SOFT_NOTICE_PREFIX)
        assert reply.snapshot_id is None
        _assert_no_cyrillic(reply.content)

        msgs = _messages_for(conversation_id)
        user_msgs = [m for m in msgs if m.role == "user"]
        soft_row = user_msgs[-1]
        assert soft_row.turn_status == "complete"
        assert soft_row.meta is not None
        assert "extraction_error" in soft_row.meta

        assert _snapshot_count(conversation_id) == 0

        snapshot = manager._graph.get_state(  # noqa: SLF001
            config={"configurable": {"thread_id": str(conversation_id)}}
        )
        values = dict(snapshot.values)
        assert values.get("current_question_index") == 1
    finally:
        pool.close()


class _BoomLLM:
    """Fake LLM that raises a non-extraction exception on structured calls."""

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        raise LLMError("boom")

    def structured(
        self, system: str, user: str, schema: type[Any], *, temperature: float = 0.0
    ) -> Any:
        raise LLMError("boom")


def test_unexpected_exception_marks_failed(scrubber: list[uuid.UUID]) -> None:
    boom = _BoomLLM()
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    checkpointer = build_checkpointer(pool)
    router = _FixedConversationRouter("subscription_recurring")
    extractor = BusinessSchemaExtractor(boom)  # type: ignore[arg-type]
    graph = build_graph(boom, router, extractor, checkpointer)  # type: ignore[arg-type]
    manager = ConversationManager(
        SessionLocal,
        graph,
        pool,
        boom,
        router,
        extractor,  # type: ignore[arg-type]
    )
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        with SessionLocal() as session:
            MessageRepo.append_user(
                session, conversation_id, "A subscription SaaS", client_message_id="boom-0"
            )
            MessageRepo.append_assistant(session, conversation_id, "ok")
            MessageRepo.mark_turn_status(
                session,
                next(
                    m
                    for m in MessageRepo.list_for(session, conversation_id)
                    if m.client_message_id == "boom-0"
                ).id,
                "complete",
            )
            session.commit()

        graph.update_state(
            {"configurable": {"thread_id": str(conversation_id)}},
            {
                "conversation_id": conversation_id,
                "detected_profile": "subscription_recurring",
                "profile_questions": load_profile("subscription_recurring")[
                    "suggested_question_order"
                ],
                "current_question_index": 1,
                "prior_schema": _empty_schema(),
                "status": "active",
            },
        )

        with pytest.raises(ManagerError):
            manager.handle_user_message(conversation_id, "tell me more", "boom-1")

        msgs = _messages_for(conversation_id)
        failed = next(m for m in msgs if m.client_message_id == "boom-1")
        assert failed.turn_status == "failed"
        banner = next(
            m for m in msgs if m.role == "assistant" and m.content.startswith("An error occurred")
        )
        assert ERROR_BANNER_TEMPLATE.split(":", 1)[0] in banner.content
        assert _snapshot_count(conversation_id) == 0
    finally:
        pool.close()


def test_no_raw_content_in_logs(
    scrubber: list[uuid.UUID], caplog: pytest.LogCaptureFixture
) -> None:
    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)
        secret = "PRIVATE-TOKEN-ABC-DEF-123"
        with caplog.at_level(logging.DEBUG, logger="venturescope.conversation.manager"):
            manager.handle_user_message(conversation_id, secret, "privacy-cmid")

        joined = "\n".join(f"{r.getMessage()} {getattr(r, 'args', '')!r}" for r in caplog.records)
        assert secret not in joined
    finally:
        pool.close()


def test_new_chat_does_not_delete_old_thread(scrubber: list[uuid.UUID]) -> None:
    manager, pool = _build_manager()
    try:
        conv_a = manager.start_conversation()
        scrubber.append(conv_a)
        manager.handle_user_message(conv_a, "A subscription SaaS", "old-0")
        manager.handle_user_message(conv_a, "Yes, use this profile", "old-1")

        snapshot_a_before = manager._graph.get_state(  # noqa: SLF001
            config={"configurable": {"thread_id": str(conv_a)}}
        )
        values_before = dict(snapshot_a_before.values)

        conv_b = manager.start_conversation()
        scrubber.append(conv_b)

        snapshot_a_after = manager._graph.get_state(  # noqa: SLF001
            config={"configurable": {"thread_id": str(conv_a)}}
        )
        values_after = dict(snapshot_a_after.values)
        assert values_after["detected_profile"] == values_before["detected_profile"]
        assert values_after["current_question_index"] == values_before["current_question_index"]
    finally:
        pool.close()


def test_no_cyrillic_in_any_assistant_reply(scrubber: list[uuid.UUID]) -> None:
    filled_schema = _empty_schema()
    filled_schema["revenue_streams"][0]["price_per_unit"]["value"] = 49
    filled_schema["revenue_streams"][0]["units_per_month_initial"]["value"] = 100
    filled_schema["customer_dynamics"]["acquisition_cost_per_customer"]["value"] = 120
    filled_schema["customer_dynamics"]["monthly_churn_rate"]["value"] = 0.05
    filled_schema["core"]["opex_salaries_monthly"]["value"] = 9000
    extractor = _StubExtractor(result_schema=filled_schema)
    manager, pool = _build_manager(extractor=extractor)
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)
        for idx in range(8):
            reply = manager.handle_user_message(
                conversation_id,
                _turn_text(idx),
                f"cy-cmid-{idx}",
            )
            _assert_no_cyrillic(reply.content)
            if reply.finalized:
                break

        msgs = _messages_for(conversation_id)
        for msg in msgs:
            _assert_no_cyrillic(msg.content)
    finally:
        pool.close()


def test_snapshot_links_to_triggering_user_message(scrubber: list[uuid.UUID]) -> None:
    filled_schema = _empty_schema()
    filled_schema["revenue_streams"][0]["price_per_unit"]["value"] = 49
    filled_schema["revenue_streams"][0]["units_per_month_initial"]["value"] = 100
    filled_schema["customer_dynamics"]["acquisition_cost_per_customer"]["value"] = 120
    filled_schema["customer_dynamics"]["monthly_churn_rate"]["value"] = 0.05
    filled_schema["core"]["opex_salaries_monthly"]["value"] = 9000
    extractor = _StubExtractor(result_schema=filled_schema)
    manager, pool = _build_manager(extractor=extractor)
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        snapshot_user_cmid: str | None = None
        for idx in range(8):
            cmid = f"snap-{idx}"
            reply = manager.handle_user_message(conversation_id, _turn_text(idx), cmid)
            if reply.snapshot_id is not None and snapshot_user_cmid is None:
                snapshot_user_cmid = cmid
                snapshot_id = reply.snapshot_id
                break
        assert snapshot_user_cmid is not None, "expected at least one snapshot to be persisted"

        with SessionLocal() as session:
            snapshot = session.get(SchemaSnapshot, snapshot_id)
            assert snapshot is not None
            linked = session.get(Message, snapshot.message_id)
            assert linked is not None
            assert linked.role == "user", (
                "SchemaSnapshot.message_id must reference the triggering user message, "
                f"got role={linked.role!r}"
            )
            assert linked.client_message_id == snapshot_user_cmid
    finally:
        pool.close()
