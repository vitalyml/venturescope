"""Integration tests for :class:`ConversationManager` (planner-driven flow).

Runs against live Postgres (``make db-up && make migrate``) and the real
LangGraph ``PostgresSaver`` checkpointer. The LLM is stubbed via
``FakeLLMClient`` and the planner agent's cached factory is monkeypatched.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from venturescope import config as app_config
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
from venturescope.conversation.router_adapter import (
    RouterAdapterSession,
    RouterTurn,
    RoutingResult,
)
from venturescope.db.engine import SessionLocal, get_engine
from venturescope.db.models import Base, Conversation, Message, SchemaSnapshot
from venturescope.db.repositories import MessageRepo
from venturescope.llm.context import current_conversation_id
from venturescope.llm.errors import LLMError
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.planner import agent as planner_agent
from venturescope.planner.config import get_planner_settings
from venturescope.planner.schema import FieldEvidence, PlannerDecision
from venturescope.schema.base import SourceType

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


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
        pool.close()  # type: ignore[attr-defined]
    yield


@pytest.fixture(autouse=True)
def _reset_planner_caches() -> Iterator[None]:
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()
    app_config.get_settings.cache_clear()
    yield
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()
    app_config.get_settings.cache_clear()


@pytest.fixture
def install_fake_llm(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    def _install(client: FakeLLMClient) -> FakeLLMClient:
        monkeypatch.setenv("VENTURESCOPE_FAKE_LLM", "1")
        app_config.get_settings.cache_clear()
        planner_agent._llm.cache_clear()
        monkeypatch.setattr(planner_agent, "_llm", lambda: client)
        return client

    yield _install
    app_config.get_settings.cache_clear()


class _FixedConversationRouter:
    def __init__(self, profile_name: str) -> None:
        self.profile_name = profile_name

    def advance(
        self,
        user_text: str,
        session_payload: RouterAdapterSession | None,
    ) -> RouterTurn:
        del user_text, session_payload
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
) -> tuple[ConversationManager, Any]:
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    checkpointer = build_checkpointer(pool)
    router = _FixedConversationRouter(router_profile)
    graph = build_graph(router, checkpointer)
    manager = ConversationManager(SessionLocal, graph, pool, router)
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


_TARGET = "revenue_streams[0].price_per_unit"


def _ask(question: str, target: str = _TARGET) -> PlannerDecision:
    return PlannerDecision(
        action="ask_user",
        target_field=target,
        user_question=question,
        reasoning="user-only field",
    )


def _evidence_high(value: float, *, unit: str = "USD/month") -> FieldEvidence:
    return FieldEvidence(
        value=value,
        unit=unit,
        source=SourceType.USER,
        confidence="high",
        note="from user",
    )


def _evidence_zero() -> FieldEvidence:
    return FieldEvidence(
        value=0.0,
        unit="USD/month",
        source=SourceType.USER,
        confidence="low",
        note="no parseable value",
    )


def _finish() -> PlannerDecision:
    return PlannerDecision(action="finish", reasoning="all collected")


def test_idempotent_submit(install_fake_llm: Any, scrubber: list[uuid.UUID]) -> None:
    install_fake_llm(FakeLLMClient(structured_responses=[_ask("What is your monthly price?")]))
    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        cmid = "idempotent-cmid-1"
        first = manager.handle_user_message(conversation_id, "I run a SaaS", cmid)
        second = manager.handle_user_message(conversation_id, "I run a SaaS", cmid)

        assert first.content == second.content
        _assert_no_cyrillic(first.content)

        msgs = _messages_for(conversation_id)
        user_rows = [m for m in msgs if m.role == "user" and m.client_message_id == cmid]
        assert len(user_rows) == 1
    finally:
        pool.close()


def test_turn_in_progress_rejected(install_fake_llm: Any, scrubber: list[uuid.UUID]) -> None:
    install_fake_llm(FakeLLMClient())
    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        with SessionLocal() as session:
            MessageRepo.append_user(
                session,
                conversation_id,
                "stale in-flight",
                client_message_id="stale-cmid",
            )
            session.commit()

        with pytest.raises(TurnInProgressError):
            manager.handle_user_message(conversation_id, "new", "new-cmid")
    finally:
        pool.close()


def test_planner_finalizes_conversation(
    install_fake_llm: Any,
    scrubber: list[uuid.UUID],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Disable calculator to isolate conversation lifecycle from calculator logic.
    monkeypatch.setattr(planner_agent, "_profile_has_calculator", lambda _: False)
    # price_per_unit is now WEB-preferred (search first, then ask). This test
    # scripts the ask_user path directly to exercise conversation finalization;
    # bypass the redirect so the scripted decision survives.
    monkeypatch.setattr(
        planner_agent,
        "_redirect_premature_ask_for_web_field",
        lambda _state, _recipes, decision: decision,
    )
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask("What is your monthly subscription price?"),
                _evidence_high(99.0),
                _finish(),
            ]
        )
    )
    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        first = manager.handle_user_message(conversation_id, "I run a SaaS", "fin-0")
        assert first.turn_status == "complete"
        assert not first.finalized
        # Planner asks region first, then currency, before any field question.
        _assert_no_cyrillic(first.content)

        region_turn = manager.handle_user_message(conversation_id, "United States", "fin-reg")
        assert region_turn.turn_status == "complete"
        assert not region_turn.finalized
        assert "currency" in region_turn.content.lower()

        currency_turn = manager.handle_user_message(conversation_id, "USD", "fin-cur")
        assert currency_turn.turn_status == "complete"
        assert not currency_turn.finalized

        tier_turn = manager.handle_user_message(conversation_id, "indie", "fin-tier")
        assert tier_turn.turn_status == "complete"
        assert not tier_turn.finalized

        second = manager.handle_user_message(conversation_id, "$99 per month", "fin-1")
        assert second.turn_status == "complete"
        assert second.finalized
        _assert_no_cyrillic(second.content)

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


def test_planner_soft_retry_prefixes_notice(
    install_fake_llm: Any,
    scrubber: list[uuid.UUID],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # price_per_unit is now WEB-preferred — bypass redirect so scripted ask_user
    # survives; this test exercises the soft-retry message format, not redirect.
    monkeypatch.setattr(
        planner_agent,
        "_redirect_premature_ask_for_web_field",
        lambda _state, _recipes, decision: decision,
    )
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask("What is your monthly subscription price?"),
                _evidence_zero(),
                _ask("Could you give the monthly price as a number?"),
            ]
        )
    )
    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        manager.handle_user_message(conversation_id, "I run a SaaS", "soft-0")
        # Planner asks region, currency, then business tier before any field question.
        manager.handle_user_message(conversation_id, "United States", "soft-reg")
        manager.handle_user_message(conversation_id, "USD", "soft-cur")
        manager.handle_user_message(conversation_id, "indie", "soft-tier")
        soft = manager.handle_user_message(conversation_id, "uhh I don't really know", "soft-1")

        assert soft.turn_status == "complete"
        assert soft.content.startswith(SOFT_NOTICE_PREFIX)
        assert soft.snapshot_id is None
        _assert_no_cyrillic(soft.content)
    finally:
        pool.close()


def test_resume_after_reload(install_fake_llm: Any, scrubber: list[uuid.UUID]) -> None:
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask("What is your monthly subscription price?"),
                _evidence_high(49.0),
                _ask("How many customers do you serve initially?"),
            ]
        )
    )
    manager, pool = _build_manager()
    conversation_id: uuid.UUID
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)
        manager.handle_user_message(conversation_id, "A subscription SaaS", "r-0")
        manager.handle_user_message(conversation_id, "$49/month", "r-1")
    finally:
        pool.close()

    manager2, pool2 = _build_manager()
    try:
        history = manager2.load_history(conversation_id)
        assert history.detected_profile == "subscription_recurring"
        user_count = len([m for m in history.messages if m.role == "user"])
        assert user_count == 2

        snapshot = manager2._graph.get_state(  # noqa: SLF001
            config={"configurable": {"thread_id": str(conversation_id)}}
        )
        values = dict(snapshot.values)
        assert values.get("detected_profile") == "subscription_recurring"
        assert values.get("planner_initialized") is True
    finally:
        pool2.close()


class _BoomRouter:
    def advance(
        self,
        user_text: str,
        session_payload: RouterAdapterSession | None,
    ) -> RouterTurn:
        del user_text, session_payload
        raise LLMError("boom")


def test_unexpected_exception_marks_failed(
    install_fake_llm: Any, scrubber: list[uuid.UUID]
) -> None:
    install_fake_llm(FakeLLMClient())

    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    try:
        checkpointer = build_checkpointer(pool)
        router = _BoomRouter()
        graph = build_graph(router, checkpointer)
        manager = ConversationManager(SessionLocal, graph, pool, router)

        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        with pytest.raises(ManagerError):
            manager.handle_user_message(conversation_id, "A subscription SaaS", "boom-0")

        msgs = _messages_for(conversation_id)
        failed = next(m for m in msgs if m.client_message_id == "boom-0")
        assert failed.turn_status == "failed"
        banner = next(
            m for m in msgs if m.role == "assistant" and m.content.startswith("An error occurred")
        )
        assert ERROR_BANNER_TEMPLATE.split(":", 1)[0] in banner.content
        assert _snapshot_count(conversation_id) == 0
    finally:
        pool.close()  # type: ignore[attr-defined]


def test_handle_user_message_binds_conversation_scope(
    install_fake_llm: Any, scrubber: list[uuid.UUID], monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_llm(FakeLLMClient())
    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        seen: list[str] = []

        def _load_messages_payload(_: uuid.UUID) -> list[dict[str, Any]]:
            seen.append(current_conversation_id())
            return []

        monkeypatch.setattr(manager, "_load_messages_payload", _load_messages_payload)
        monkeypatch.setattr(
            manager,
            "_invoke_graph",
            lambda conversation_id, state_in, **_: {
                "assistant_reply": "ok",
                "status": "complete",
                "detected_profile": None,
            },
        )

        manager.handle_user_message(conversation_id, "hello", "scope-0")

        assert seen == [str(conversation_id)]
        assert current_conversation_id() == "unknown"
    finally:
        pool.close()


def test_handle_user_message_scope_resets_after_failure(
    scrubber: list[uuid.UUID], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    try:
        checkpointer = build_checkpointer(pool)
        router = _BoomRouter()
        graph = build_graph(router, checkpointer)
        manager = ConversationManager(SessionLocal, graph, pool, router)

        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        assert current_conversation_id() == "unknown"

        observed: list[str] = []

        def _load_messages_payload(_: uuid.UUID) -> list[dict[str, Any]]:
            observed.append(current_conversation_id())
            return []

        monkeypatch.setattr(manager, "_load_messages_payload", _load_messages_payload)

        with pytest.raises(ManagerError, match="boom"):
            manager.handle_user_message(conversation_id, "A subscription SaaS", "boom-1")

        assert observed == [str(conversation_id)]
        assert current_conversation_id() == "unknown"
    finally:
        pool.close()  # type: ignore[attr-defined]


def test_no_raw_content_in_logs(
    install_fake_llm: Any,
    scrubber: list[uuid.UUID],
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    install_fake_llm(FakeLLMClient(structured_responses=[_ask("What is your monthly price?")]))
    loguru_caplog_bridge(get_settings(), logger_name="venturescope.conversation.manager")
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


def test_new_chat_does_not_delete_old_thread(
    install_fake_llm: Any, scrubber: list[uuid.UUID]
) -> None:
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask("What is your monthly subscription price?"),
            ]
        )
    )
    manager, pool = _build_manager()
    try:
        conv_a = manager.start_conversation()
        scrubber.append(conv_a)
        manager.handle_user_message(conv_a, "A subscription SaaS", "old-0")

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
        assert values_after.get("planner_initialized") == values_before.get("planner_initialized")
    finally:
        pool.close()


def test_snapshot_links_to_triggering_user_message(
    install_fake_llm: Any, scrubber: list[uuid.UUID]
) -> None:
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask("What is your monthly subscription price?"),
                _evidence_high(49.0),
                _ask("How many customers do you serve initially?"),
            ]
        )
    )
    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        manager.handle_user_message(conversation_id, "A subscription SaaS", "snap-0")
        snapshot_cmid = "snap-1"
        reply = manager.handle_user_message(conversation_id, "$49/month", snapshot_cmid)

        assert reply.snapshot_id is not None, "expected planner extraction to persist a snapshot"
        snapshot_id = reply.snapshot_id

        with SessionLocal() as session:
            snapshot = session.get(SchemaSnapshot, snapshot_id)
            assert snapshot is not None
            linked = session.get(Message, snapshot.message_id)
            assert linked is not None
            assert linked.role == "user"
            assert linked.client_message_id == snapshot_cmid
    finally:
        pool.close()
