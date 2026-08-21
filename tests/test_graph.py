"""Tests for the planner-driven LangGraph conversation workflow."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any
from uuid import UUID, uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from venturescope import config as app_config
from venturescope.conversation import graph as graph_module
from venturescope.conversation.graph import (
    SOFT_NOTICE_PREFIX,
    CompiledConversationGraph,
    build_graph,
    run_turn,
)
from venturescope.conversation.intake import OFF_TOPIC_REDIRECT_REPLY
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
def allow_generic_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Widen the supported-profile gate so planner tests can drive the generic
    stand-in profile end-to-end. Real routing never emits ``generic``; tests use
    it as a profile-agnostic fixture to exercise planner mechanics."""
    monkeypatch.setattr(
        graph_module,
        "SUPPORTED_PROFILES",
        graph_module.SUPPORTED_PROFILES | {"generic"},
    )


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


class RaisingConversationRouter:
    def advance(
        self,
        user_text: str,
        session_payload: RouterAdapterSession | None,
    ) -> RouterTurn:
        del user_text, session_payload
        raise AssertionError("router should not be called for off-topic intake")


class OpenQuestionRouter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, RouterAdapterSession | None]] = []

    def advance(
        self,
        user_text: str,
        session_payload: RouterAdapterSession | None,
    ) -> RouterTurn:
        self.calls.append((user_text, session_payload))
        if session_payload is None:
            return RouterTurn(
                question_text="What does the product do for customers?",
                question_options=(),
                session_payload=RouterAdapterSession.model_validate(
                    {
                        "pending_question": {
                            "text": "What does the product do for customers?",
                            "options": [],
                            "allow_free_text": True,
                        }
                    }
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


def _build_outer(
    *,
    router_profile: str,
    llm: FakeLLMClient | None = None,
) -> tuple[CompiledConversationGraph, InMemorySaver]:
    saver = InMemorySaver()
    graph = build_graph(FixedConversationRouter(router_profile), saver, llm=llm or FakeLLMClient())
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
    """Evidence the planner will reject as unusable no-data output."""
    return FieldEvidence(
        value=0.0,
        unit="USD/month",
        source=SourceType.USER,
        confidence="low",
        note="user gave nothing parseable",
    )


def _finish() -> PlannerDecision:
    return PlannerDecision(action="finish", reasoning="all collected")


def _assert_english(text: str) -> None:
    assert text
    assert not _CYRILLIC_RE.search(text)


def test_router_clarifier_short_circuits_planner(install_fake_llm: Any) -> None:
    """When router emits a clarifying question, planner is not invoked."""
    install_fake_llm(FakeLLMClient())

    saver = InMemorySaver()
    graph = build_graph(QuestionThenCompleteRouter(), saver, llm=FakeLLMClient())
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


def test_first_turn_off_topic_redirects_without_router_failure() -> None:
    saver = InMemorySaver()
    graph = build_graph(
        RaisingConversationRouter(),
        saver,
        llm=FakeLLMClient(structured_responses=[{"is_off_topic": True}]),
    )
    conversation_id = uuid4()

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [
                {
                    "role": "user",
                    "content": "Could you help me find an interesting YouTube video?",
                    "seq": 0,
                }
            ],
            "last_user_message": "Could you help me find an interesting YouTube video?",
        },
        thread_id=str(conversation_id),
    )

    assert state_out.get("detected_profile") is None
    assert state_out["assistant_reply"] == OFF_TOPIC_REDIRECT_REPLY
    assert state_out["status"] == "active"
    assert state_out.get("router_session") is None
    assert state_out["suggested_answers"] == []


def test_router_question_is_shown_before_financial_interview() -> None:
    saver = InMemorySaver()
    graph = build_graph(QuestionThenCompleteRouter(), saver, llm=FakeLLMClient())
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


def test_off_topic_reply_to_open_router_question_reasks_without_advancing_router() -> None:
    saver = InMemorySaver()
    router = OpenQuestionRouter()
    graph = build_graph(
        router,
        saver,
        llm=FakeLLMClient(
            structured_responses=[
                {"is_off_topic": False},
                {"is_off_topic": True},
            ]
        ),
    )
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    first = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "An app for people", "seq": 0}],
            "last_user_message": "An app for people",
        },
        thread_id=thread_id,
    )

    assert first["assistant_reply"] == "What does the product do for customers?"
    assert first["suggested_answers"] == []
    assert len(router.calls) == 1

    second = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "Can you recommend a YouTube video?",
        },
        thread_id=thread_id,
    )

    assert second.get("detected_profile") is None
    assert (
        second["assistant_reply"] == "I can help classify and model a startup business idea. "
        "What does the product do for customers?"
    )
    assert second["router_session"] == first["router_session"]
    assert len(router.calls) == 1


def test_router_multi_turn_dialog_then_planner_asks(
    install_fake_llm: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After the router resolves on the second turn, planner asks its first field."""
    target = "revenue_streams[0].price_per_unit"
    # price_per_unit is WEB-preferred; scripted ask_user would be redirected to
    # search by _redirect_premature_ask_for_web_field. This test exercises
    # router→planner handoff, not the redirect — bypass it.
    monkeypatch.setattr(
        planner_agent,
        "_redirect_premature_ask_for_web_field",
        lambda _state, _recipes, decision: decision,
    )
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask(target, "What is your monthly subscription price?"),
            ]
        )
    )

    saver = InMemorySaver()
    graph = build_graph(QuestionThenCompleteRouter(), saver, llm=FakeLLMClient())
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
    assert second["new_schema"]["active_profile_name"] == "subscription_recurring"
    assert second["new_schema"]["domain_profile_name"] == "subscription_recurring"
    assert second["new_schema"]["schema_revision"] == 1
    assert second["new_schema"]["input_revision"] == 1
    # Planner asks region first, then currency, before any field question.
    assert (
        "based" in second["assistant_reply"].lower()
        or "region" in second["assistant_reply"].lower()
        or "country" in second["assistant_reply"].lower()
    )
    _assert_english(second["assistant_reply"])

    third = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "United States",
        },
        thread_id=thread_id,
    )
    assert "currency" in third["assistant_reply"].lower()
    _assert_english(third["assistant_reply"])

    fourth = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "USD",
        },
        thread_id=thread_id,
    )
    reply_lower = fourth["assistant_reply"].lower()
    assert "tier" in reply_lower or "scale" in reply_lower
    _assert_english(fourth["assistant_reply"])

    fifth = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "indie",
        },
        thread_id=thread_id,
    )
    assert fifth["assistant_reply"] == "What is your monthly subscription price?"
    _assert_english(fifth["assistant_reply"])


def test_first_turn_routes_then_planner_asks_field(
    install_fake_llm: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fixed router resolves on turn 1; planner emits its first ask_user."""
    target = "revenue_streams[0].price_per_unit"
    # price_per_unit is WEB-preferred; scripted ask_user would be redirected to
    # search. Bypass — this test is about the router→planner handoff.
    monkeypatch.setattr(
        planner_agent,
        "_redirect_premature_ask_for_web_field",
        lambda _state, _recipes, decision: decision,
    )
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
    assert state_out["new_schema"]["active_profile_name"] == "subscription_recurring"
    assert state_out["new_schema"]["domain_profile_name"] == "subscription_recurring"
    assert state_out["new_schema"]["schema_revision"] == 1
    assert state_out["new_schema"]["input_revision"] == 1
    # Planner asks region first, then currency, before any field question.
    assert state_out["planner_target_field"] == "core.region"
    _assert_english(state_out["assistant_reply"])

    state_out = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "United States"},
        thread_id=str(conversation_id),
    )
    assert state_out["planner_target_field"] == "core.currency"

    state_out = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "USD"},
        thread_id=str(conversation_id),
    )
    assert state_out["planner_target_field"] == "core.business_tier"

    state_out = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "indie"},
        thread_id=str(conversation_id),
    )
    assert state_out["assistant_reply"] == "What is your monthly subscription price?"
    assert state_out["planner_target_field"] == target
    _assert_english(state_out["assistant_reply"])


def test_soft_extraction_retry_falls_back_to_notice(
    install_fake_llm: Any, allow_generic_profile: None
) -> None:
    """Same-target re-ask + no scripted rephrase → fall back to the soft-retry banner.

    The fake LLM has no ``text_responses``, so ``build_retry_question_text`` raises
    internally and returns ``None``; the outer graph then prefixes ``SOFT_NOTICE_PREFIX``.
    """
    target = "revenue_streams[0].price_per_unit"
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask(target, "What is your monthly subscription price?"),
                _evidence_zero(),
                _ask(target, "Could you give the monthly price as a number?"),
            ]
        )
    )

    graph, _ = _build_outer(router_profile="generic")
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    first = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I sell consulting packages", "seq": 0}],
            "last_user_message": "I sell consulting packages",
        },
        thread_id=thread_id,
    )
    # Planner asks region first, then currency, before any field question.
    assert first["planner_target_field"] == "core.region"

    region_done = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "United States"},
        thread_id=thread_id,
    )
    assert region_done["planner_target_field"] == "core.currency"

    currency_done = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "USD"},
        thread_id=thread_id,
    )
    assert currency_done["planner_target_field"] == "core.business_tier"

    second = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "indie"},
        thread_id=thread_id,
    )
    assert second["assistant_reply"] == "What is your monthly subscription price?"
    assert second["planner_target_field"] == target

    third = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "uhh I don't really know",
        },
        thread_id=thread_id,
    )

    assert third["planner_target_field"] == target
    assert third["assistant_reply"].startswith(SOFT_NOTICE_PREFIX)
    assert "Could you give the monthly price as a number?" in third["assistant_reply"]
    _assert_english(third["assistant_reply"])


def test_soft_extraction_retry_rephrases_question(
    install_fake_llm: Any, allow_generic_profile: None
) -> None:
    """Same-target re-ask + a scripted rephrase → reworded question, no verbatim repeat."""
    target = "revenue_streams[0].price_per_unit"
    rephrased = "I couldn't read a number there — what monthly price do you charge, in US dollars?"
    install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                _ask(target, "What is your monthly subscription price?"),
                _evidence_zero(),
                _ask(target, "What is your monthly subscription price?"),
            ],
        )
    )

    # The outer graph holds its own LLM client (intake guard + retry rephrase); give it
    # only the rephrase text response, keyed so the intake guard's structured() call is
    # unaffected and falls open as usual.
    graph, _ = _build_outer(
        router_profile="generic",
        llm=FakeLLMClient(text_responses={("you rephrase", ""): rephrased}),
    )
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I sell consulting packages", "seq": 0}],
            "last_user_message": "I sell consulting packages",
        },
        thread_id=thread_id,
    )
    run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "United States"},
        thread_id=thread_id,
    )
    run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "USD"},
        thread_id=thread_id,
    )
    second = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "indie"},
        thread_id=thread_id,
    )
    assert second["assistant_reply"] == "What is your monthly subscription price?"
    assert second["planner_target_field"] == target

    third = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "uhh I don't really know"},
        thread_id=thread_id,
    )

    assert third["planner_target_field"] == target
    # The retry must not be a verbatim repeat and must not carry the raw fallback banner.
    assert third["assistant_reply"] == rephrased
    assert not third["assistant_reply"].startswith(SOFT_NOTICE_PREFIX)
    assert third["assistant_reply"] != second["assistant_reply"]
    _assert_english(third["assistant_reply"])


def test_finalizes_when_planner_decides_finish(
    install_fake_llm: Any, allow_generic_profile: None
) -> None:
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

    graph, _ = _build_outer(router_profile="generic")
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    first = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I sell consulting packages", "seq": 0}],
            "last_user_message": "I sell consulting packages",
        },
        thread_id=thread_id,
    )
    # Planner asks region first, then currency, before any field question.
    assert first["planner_target_field"] == "core.region"
    assert first.get("status") != "finalized"

    region_done = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "United States"},
        thread_id=thread_id,
    )
    assert region_done["planner_target_field"] == "core.currency"

    currency_done = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "USD"},
        thread_id=thread_id,
    )
    assert currency_done["planner_target_field"] == "core.business_tier"

    second = run_turn(
        graph,
        {"conversation_id": conversation_id, "last_user_message": "indie"},
        thread_id=thread_id,
    )
    assert second["assistant_reply"] == "Price per month?"
    assert second.get("status") != "finalized"

    third = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "$99 per month",
        },
        thread_id=thread_id,
    )

    assert third["status"] == "finalized"
    assert third["assistant_reply"].startswith("Profile: Generic (fallback).")
    assert "Key parameters collected:" in third["assistant_reply"]
    _assert_english(third["assistant_reply"])


def test_run_turn_supports_implicit_conversation_id_from_thread_id(
    install_fake_llm: Any, allow_generic_profile: None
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
