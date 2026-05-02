"""Round-trip and confirmation tests for the typed RouterAdapterSession.

Builds a minimal StateGraph backed by the project's real PostgresSaver
checkpointer (same pool/setup pattern used in ``tests/test_manager.py``)
and verifies that a ``RouterAdapterSession`` written through the graph
survives a full Postgres-backed checkpoint write/read cycle.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

from venturescope.config import get_settings
from venturescope.conversation.checkpointer import (
    build_checkpointer,
    build_checkpointer_pool,
    setup_checkpointer,
)
from venturescope.conversation.router_adapter import (
    RouterAdapterSession,
    RoutingResult,
    SchemaDialogRouter,
)
from venturescope.conversation.state import ConversationState


@pytest.fixture(scope="module", autouse=True)
def _checkpointer_schema() -> Iterator[None]:
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    try:
        setup_checkpointer(pool, settings.langgraph_schema)
    finally:
        pool.close()
    yield


def test_router_adapter_session_round_trips_via_postgres_checkpointer() -> None:
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    try:
        checkpointer = build_checkpointer(pool)

        original = RouterAdapterSession(
            awaiting_confirmation=True,
            profile_name="generic",
            confidence=0.9,
            rationale="Generic fits broadly",
            raw={"top": "generic"},
        )

        def _write_router_session(state: ConversationState) -> dict[str, Any]:
            _ = state
            return {"router_session": original}

        workflow: StateGraph = StateGraph(ConversationState)
        workflow.add_node("write_router_session", _write_router_session)
        workflow.add_edge(START, "write_router_session")
        workflow.add_edge("write_router_session", END)
        graph = workflow.compile(checkpointer=checkpointer)

        conversation_id = uuid.uuid4()
        config = {"configurable": {"thread_id": str(conversation_id)}}
        graph.invoke(
            ConversationState(conversation_id=conversation_id),
            config,
        )

        snapshot = graph.get_state(config)
        loaded_session = snapshot.values["router_session"]

        assert isinstance(loaded_session, RouterAdapterSession)
        assert loaded_session.awaiting_confirmation is True
        assert loaded_session.profile_name == "generic"
        assert loaded_session.confidence == 0.9
        assert loaded_session.rationale == "Generic fits broadly"
        assert loaded_session.raw == {"top": "generic"}
    finally:
        pool.close()


def test_schema_dialog_router_confirms_generic_profile_on_yes() -> None:
    router = SchemaDialogRouter()
    session = RouterAdapterSession(
        awaiting_confirmation=True,
        profile_name="generic",
        confidence=0.75,
        rationale="Generic chosen",
        raw={"top": "generic"},
    )

    turn = router.advance("yes", session)

    assert isinstance(turn.routing_result, RoutingResult)
    assert turn.routing_result.profile_name == "generic"
    assert turn.routing_result.confidence == 0.75
    assert turn.routing_result.rationale == "Generic chosen"
    assert turn.session_payload is None
    assert turn.question_text is None
