"""Tests for the planner-driven LangGraph conversation workflow."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any
from uuid import UUID, uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from venturescope import config as app_config
from venturescope.conversation.graph import (
    SOFT_NOTICE_PREFIX,
    CompiledConversationGraph,
    build_graph,
    run_turn,
)
from venturescope.conversation.router_adapter import (
    RouterAdapterSession,
    RouterTurn,
    RoutingResult,
)
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.planner import agent as planner_agent
from venturescope.planner.config import get_planner_settings
from venturescope.planner.schema import FieldEvidence, PlannerDecision
from venturescope.schema.base import SourceType

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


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
    """Install a FakeLLMClient as the planner LLM via the canonical pattern."""

    def _install(client: FakeLLMClient) -> None:
        monkeypatch.setenv("VENTURESCOPE_FAKE_LLM", "1")
        app_config.get_settings.cache_clear()
        planner_agent._llm.cache_clear()
        monkeypatch.setattr(planner_agent, "_llm", lambda: client)

    yield _install
    app_config.get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FixedConversationRouter:
    """Returns a routing result immediately, bypassing confirmation dialog."""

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


class QuestionThenCompleteRouter:
    """Asks one clarifying question, then resolves to subscription_recurring."""

    def advance(
        self,
        user_text: str,
        session_payload: RouterAdapterSession | None,
    ) -> RouterTurn:
        if session_payload is None:
            return RouterTurn(
                question_text="Which revenue model is the primary one?",
                question_options=("Subscription", "One-time purchases"),
                session_payload=RouterAdapterSession(
                    awaiting_confirmation=False,
                    raw={"pending": True, "idea": user_text},
                ),
            )
        return RouterTurn(
            routing_result=RoutingResult(
                profile_name="subscription_recurring",
                confidence=0.8,
                rationale="The clarification points to subscription revenue.",
                raw={"answer": user_text},
            )
        )


def _build_outer(*, router_profile: str) -> tuple[CompiledConversationGraph, InMemorySaver]:
    saver = InMemorySaver()
    graph = build_graph(FixedConversationRouter(router_profile), saver)
    return graph, saver


def _ask(target: str, question: str, *, suggested: list[str] | None = None) -> PlannerDecision:
    return PlannerDecision(
        action="ask_user",
        target_field=target,
        user_question=question,
        reasoning="user-only field",
        suggested_answers=suggested or [],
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
    """Evidence the planner will reject (value==0) → records 'no_data'."""
    return FieldEvidence(
        value=0.0,
        unit="USD/month",
        source=SourceType.USER,
        confidence="medium",
        note="user gave nothing parseable",
    )


def _finish() -> PlannerDecision:
    return PlannerDecision(action="finish", reasoning="all collected")


def _assert_english(text: str) -> None:
    assert text
    assert not _CYRILLIC_RE.search(text)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_router_clarifier_short_circuits_planner(install_fake_llm: Any) -> None:
    """When router emits a clarifying question, planner is not invoked."""
    # Install a fake LLM that would error if invoked, to prove planner is skipped.
    install_fake_llm(FakeLLMClient())

    saver = InMemorySaver()
    graph = build_graph(QuestionThenCompleteRouter(), saver)
    conversation_id = uuid4()

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I sell software", "seq": 0}],
            "last_user_message": "I sell software",
        },
        thread_id=str(conversation_id),
    )

    assert state_out.get("detected_profile") is None
    assert state_out["assistant_reply"] == "Which revenue model is the primary one?"
    assert state_out["suggested_answers"] == ["Subscription", "One-time purchases"]
    assert state_out["router_session"] is not None
    _assert_english(state_out["assistant_reply"])


def test_router_multi_turn_dialog_then_planner_asks(install_fake_llm: Any) -> None:
    """After the router resolves on the second turn, planner asks its first field."""
    target = "revenue_streams[0].price_per_unit"
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask(target, "What is your monthly subscription price?"),
            ]
        )
    )

    saver = InMemorySaver()
    graph = build_graph(QuestionThenCompleteRouter(), saver)
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    first = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I sell software", "seq": 0}],
            "last_user_message": "I sell software",
        },
        thread_id=thread_id,
    )
    assert first["assistant_reply"] == "Which revenue model is the primary one?"
    assert first.get("detected_profile") is None

    second = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "Subscriptions are the main model.",
        },
        thread_id=thread_id,
    )

    assert second["detected_profile"] == "subscription_recurring"
    assert second["assistant_reply"] == "What is your monthly subscription price?"
    _assert_english(second["assistant_reply"])


def test_first_turn_routes_then_planner_asks_field(install_fake_llm: Any) -> None:
    """A fixed router resolves on turn 1; planner emits its first ask_user."""
    target = "revenue_streams[0].price_per_unit"
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask(target, "What is your monthly subscription price?"),
            ]
        )
    )

    graph, _ = _build_outer(router_profile="subscription_recurring")
    conversation_id = uuid4()

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I run a SaaS", "seq": 0}],
            "last_user_message": "I run a SaaS",
        },
        thread_id=str(conversation_id),
    )

    assert state_out["detected_profile"] == "subscription_recurring"
    assert state_out["assistant_reply"] == "What is your monthly subscription price?"
    assert state_out["planner_target_field"] == target
    _assert_english(state_out["assistant_reply"])


def test_soft_extraction_retry_prefixes_notice(install_fake_llm: Any) -> None:
    """Two consecutive ask_user calls with the same target → soft-retry banner."""
    target = "revenue_streams[0].price_per_unit"
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask(target, "What is your monthly subscription price?"),
                _evidence_zero(),  # planner rejects → records no_data, schema unchanged
                _ask(target, "Could you give the monthly price as a number?"),
            ]
        )
    )

    graph, _ = _build_outer(router_profile="subscription_recurring")
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    first = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I run a SaaS", "seq": 0}],
            "last_user_message": "I run a SaaS",
        },
        thread_id=thread_id,
    )
    assert first["assistant_reply"] == "What is your monthly subscription price?"
    assert first["planner_target_field"] == target

    second = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "uhh I don't really know",
        },
        thread_id=thread_id,
    )

    assert second["planner_target_field"] == target
    assert second["assistant_reply"].startswith(SOFT_NOTICE_PREFIX)
    assert "Could you give the monthly price as a number?" in second["assistant_reply"]
    _assert_english(second["assistant_reply"])


def test_finalizes_when_planner_decides_finish(install_fake_llm: Any) -> None:
    """Planner returns finish → outer graph reports finalized + bullet summary."""
    target = "revenue_streams[0].price_per_unit"
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask(target, "Price per month?"),
                _evidence_high(99.0),
                _finish(),
            ]
        )
    )

    graph, _ = _build_outer(router_profile="subscription_recurring")
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    first = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I run a SaaS", "seq": 0}],
            "last_user_message": "I run a SaaS",
        },
        thread_id=thread_id,
    )
    assert first["assistant_reply"] == "Price per month?"
    assert first.get("status") != "finalized"

    second = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "$99 per month",
        },
        thread_id=thread_id,
    )

    assert second["status"] == "finalized"
    assert second["assistant_reply"].startswith("Profile: Subscription / Recurring Model.")
    assert "Key parameters collected:" in second["assistant_reply"]
    _assert_english(second["assistant_reply"])


def test_run_turn_supports_implicit_conversation_id_from_thread_id(
    install_fake_llm: Any,
) -> None:
    """When state_in omits conversation_id, run_turn derives it from thread_id."""
    target = "revenue_streams[0].price_per_unit"
    install_fake_llm(FakeLLMClient(structured_responses=[_ask(target, "Price per month?")]))

    graph, _ = _build_outer(router_profile="generic")
    conversation_id = uuid4()

    state_out = run_turn(
        graph,
        {"last_user_message": "We manufacture equipment."},
        thread_id=str(conversation_id),
    )

    assert state_out["conversation_id"] == UUID(str(conversation_id))
    _assert_english(state_out["assistant_reply"])
