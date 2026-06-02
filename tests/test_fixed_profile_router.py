"""Tests for FixedProfileRouter and VENTURESCOPE_ROUTER config validation."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from venturescope import config as app_config
from venturescope.config import get_settings
from venturescope.conversation.checkpointer import (
    build_checkpointer,
    build_checkpointer_pool,
    setup_checkpointer,
)
from venturescope.conversation.graph import build_graph
from venturescope.conversation.manager import ConversationManager
from venturescope.conversation.router_adapter import (
    FixedProfileRouter,
    SchemaDialogRouter,
    build_router,
)
from venturescope.db.engine import SessionLocal, get_engine
from venturescope.db.models import Base, Conversation
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.planner import agent as planner_agent
from venturescope.planner.config import get_planner_settings
from venturescope.planner.schema import PlannerDecision


def test_fixed_router_shape() -> None:
    r = FixedProfileRouter("generic")
    turn = r.advance("anything", None)
    assert turn.routing_result is not None
    assert turn.routing_result.profile_name == "generic"
    assert turn.routing_result.confidence == 1.0
    assert turn.routing_result.rationale == "fixed by configuration"
    assert turn.routing_result.raw == {"source": "fixed"}
    assert turn.session_payload is None
    assert turn.question_text is None
    assert turn.question_options == ()


def test_config_validates_agentic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VENTURESCOPE_ROUTER", "agentic")
    monkeypatch.setenv("VENTURESCOPE_DATABASE_URL", "postgresql+psycopg://x/x")
    get_settings.cache_clear()
    try:
        assert get_settings().router_spec == "agentic"
    finally:
        get_settings.cache_clear()


def test_config_validates_fixed_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VENTURESCOPE_ROUTER", "fixed:generic")
    monkeypatch.setenv("VENTURESCOPE_DATABASE_URL", "postgresql+psycopg://x/x")
    get_settings.cache_clear()
    try:
        assert get_settings().router_spec == "fixed:generic"
    finally:
        get_settings.cache_clear()


def test_unknown_profile_rejected_at_config_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VENTURESCOPE_ROUTER", "fixed:zzznope")
    monkeypatch.setenv("VENTURESCOPE_DATABASE_URL", "postgresql+psycopg://x/x")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValueError, match="Unknown router profile"):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_garbage_spec_rejected_at_config_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VENTURESCOPE_ROUTER", "banana")
    monkeypatch.setenv("VENTURESCOPE_DATABASE_URL", "postgresql+psycopg://x/x")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValueError, match="Invalid VENTURESCOPE_ROUTER"):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_build_router_returns_fixed_for_fixed_spec() -> None:
    settings = SimpleNamespace(router_spec="fixed:generic", fake_router_client=False)
    router = build_router(settings)
    assert isinstance(router, FixedProfileRouter)


def test_build_router_returns_agentic_for_agentic_spec() -> None:
    settings = SimpleNamespace(router_spec="agentic", fake_router_client=False)
    router = build_router(settings)
    assert isinstance(router, SchemaDialogRouter)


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


def _wipe_conversation(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        conv = session.get(Conversation, conversation_id)
        if conv is not None:
            session.delete(conv)
            session.commit()


def test_fixed_router_skips_confirmation_in_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_FAKE_LLM", "1")
    app_config.get_settings.cache_clear()
    get_planner_settings.cache_clear()
    planner_agent._llm.cache_clear()
    monkeypatch.setattr(
        planner_agent,
        "_llm",
        lambda: FakeLLMClient(
            structured_responses=[
                PlannerDecision(
                    action="ask_user",
                    target_field="core.region",
                    user_question="Which region or country are you focused on?",
                    reasoning="user-only field",
                ),
            ]
        ),
    )

    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    checkpointer = build_checkpointer(pool)
    router = FixedProfileRouter("subscription_recurring")
    graph = build_graph(router, checkpointer)
    manager = ConversationManager(SessionLocal, graph, pool, router)

    conversation_id: uuid.UUID | None = None
    try:
        conversation_id = manager.start_conversation()
        reply = manager.handle_user_message(
            conversation_id, "I run a generic business", "fixed-no-confirm-0"
        )
        assert "Does that look right" not in reply.content
        with SessionLocal() as session:
            conv = session.get(Conversation, conversation_id)
            assert conv is not None
            assert conv.detected_profile == "subscription_recurring"
    finally:
        pool.close()
        if conversation_id is not None:
            _wipe_conversation(conversation_id)
