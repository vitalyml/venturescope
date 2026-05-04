"""Tests for the LangGraph conversation workflow."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from venturescope.conversation.graph import (
    SOFT_NOTICE_PREFIX,
    build_graph,
    is_profile_complete,
    run_turn,
)
from venturescope.conversation.intake import OFF_TOPIC_REDIRECT_REPLY
from venturescope.conversation.router_adapter import RouterTurn, RoutingResult
from venturescope.conversation.state import FIELD_TO_PATH
from venturescope.extraction import (
    BusinessSchemaExtractor,
    ExtractionError,
    ExtractionRequest,
    ExtractionResult,
)
from venturescope.extraction.prompts import PromptBuilder
from venturescope.llm.client import LLMClient
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.schema.business import BusinessSchema
from venturescope.schema.profiles import load_profile

if TYPE_CHECKING:
    from venturescope.conversation.graph import CompiledConversationGraph

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


class SpyExtractor:
    def __init__(
        self,
        *,
        result_schema: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result_schema: dict[str, Any] = result_schema or BusinessSchema.empty().model_dump()
        self.error: Exception | None = error
        self.calls: list[SimpleNamespace] = []

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        self.calls.append(SimpleNamespace(request=request))
        if self.error is not None:
            raise self.error
        return ExtractionResult(
            partial_schema=self.result_schema,
            extraction_notes="ok",
            confidence=1.0,
        )


class SpyCompleteLLM:
    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.complete_calls: list[SimpleNamespace] = []

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        self.complete_calls.append(
            SimpleNamespace(system=system, user=user, temperature=temperature)
        )
        return self.response_text

    def structured(
        self, system: str, user: str, schema: type[Any], *, temperature: float = 0.0
    ) -> Any:
        raise AssertionError("structured() should not be called in this test")

    def chat_completion(self, **kwargs: Any) -> Any:
        raise AssertionError("chat_completion() should not be called in this test")

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Any:
        raise AssertionError("complete_with_tools() should not be called in this test")


class FixedConversationRouter:
    """Returns a routing result immediately, bypassing confirmation dialog."""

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


class QuestionThenCompleteRouter:
    def advance(
        self,
        user_text: str,
        session_payload: dict[str, Any] | None,
    ) -> RouterTurn:
        if session_payload is None:
            return RouterTurn(
                question_text="Which revenue model is the primary one?",
                question_options=("Subscription", "One-time purchases"),
                session_payload={"pending": True, "idea": user_text},
            )
        return RouterTurn(
            routing_result=RoutingResult(
                profile_name="subscription_recurring",
                confidence=0.8,
                rationale="The clarification points to subscription revenue.",
                raw={"dialogue": [session_payload, {"answer": user_text}]},
            )
        )


class RaisingConversationRouter:
    def advance(
        self,
        user_text: str,
        session_payload: dict[str, Any] | None,
    ) -> RouterTurn:
        _ = user_text, session_payload
        raise AssertionError("router should not be called for off-topic intake")


class OpenQuestionRouter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def advance(
        self,
        user_text: str,
        session_payload: dict[str, Any] | None,
    ) -> RouterTurn:
        self.calls.append((user_text, session_payload))
        if session_payload is None:
            return RouterTurn(
                question_text="What does the product do for customers?",
                question_options=(),
                session_payload={
                    "pending_question": {
                        "text": "What does the product do for customers?",
                        "options": [],
                        "allow_free_text": True,
                    }
                },
            )
        return RouterTurn(
            routing_result=RoutingResult(
                profile_name="subscription_recurring",
                confidence=0.8,
                rationale="The clarification points to subscription revenue.",
                raw={"dialogue": [session_payload, {"answer": user_text}]},
            )
        )


def _empty_schema() -> dict[str, Any]:
    return BusinessSchema.empty().model_dump()


def _graph(
    *,
    router_profile: str,
    llm: LLMClient | None = None,
    extractor: SpyExtractor | BusinessSchemaExtractor | None = None,
) -> tuple[CompiledConversationGraph, InMemorySaver]:
    saver = InMemorySaver()
    fake_llm = llm or FakeLLMClient()
    graph = build_graph(
        fake_llm,
        FixedConversationRouter(router_profile),
        extractor or BusinessSchemaExtractor(fake_llm),
        saver,
    )
    return graph, saver


def _assert_english(text: str) -> None:
    assert text
    assert not _CYRILLIC_RE.search(text)


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def test_first_turn_classifies_and_asks() -> None:
    graph, _ = _graph(router_profile="subscription_recurring")
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    profile = load_profile("subscription_recurring")

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I run a subscription SaaS", "seq": 0}],
            "last_user_message": "I run a subscription SaaS",
        },
        thread_id=thread_id,
    )

    assert state_out["detected_profile"] == "subscription_recurring"
    assert state_out["profile_questions"] == profile["suggested_question_order"]
    assert state_out["current_question_index"] == 1
    assert (
        'Your idea looks closest to the "Subscription / Recurring Model" profile.'
        in state_out["assistant_reply"]
    )
    _assert_english(state_out["assistant_reply"])


def test_first_turn_off_topic_redirects_without_router_failure() -> None:
    saver = InMemorySaver()
    graph = build_graph(
        FakeLLMClient(structured_responses=[{"is_off_topic": True}]),
        RaisingConversationRouter(),
        SpyExtractor(result_schema=_empty_schema()),
        saver,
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
    graph = build_graph(
        FakeLLMClient(),
        QuestionThenCompleteRouter(),
        SpyExtractor(result_schema=_empty_schema()),
        saver,
    )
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
    assert state_out["router_session"] == {"pending": True, "idea": "I sell software"}
    assert state_out["current_question_index"] == 0


def test_off_topic_reply_to_open_router_question_reasks_without_advancing_router() -> None:
    saver = InMemorySaver()
    router = OpenQuestionRouter()
    graph = build_graph(
        FakeLLMClient(
            structured_responses=[
                {"is_off_topic": False},
                {"is_off_topic": True},
            ]
        ),
        router,
        SpyExtractor(result_schema=_empty_schema()),
        saver,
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


def test_router_multi_turn_dialog_then_profile_detected() -> None:
    saver = InMemorySaver()
    graph = build_graph(
        FakeLLMClient(),
        QuestionThenCompleteRouter(),
        SpyExtractor(result_schema=_empty_schema()),
        saver,
    )
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "I sell software", "seq": 0}],
            "last_user_message": "I sell software",
        },
        thread_id=thread_id,
    )

    assert state_out.get("detected_profile") is None
    assert state_out["assistant_reply"] == "Which revenue model is the primary one?"
    assert state_out["suggested_answers"] == ["Subscription", "One-time purchases"]
    assert state_out["router_session"] == {"pending": True, "idea": "I sell software"}

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "Subscriptions are the main model.",
        },
        thread_id=thread_id,
    )

    assert state_out["detected_profile"] == "subscription_recurring"
    assert (
        state_out["profile_questions"]
        == load_profile("subscription_recurring")["suggested_question_order"]
    )
    assert state_out["current_question_index"] == 1


def test_off_topic_reply_to_profile_question_reasks_without_extraction() -> None:
    spy_extractor = SpyExtractor(error=AssertionError("extractor should not be called"))
    graph, _ = _graph(
        router_profile="subscription_recurring",
        llm=FakeLLMClient(structured_responses=[{"is_off_topic": True}]),
        extractor=spy_extractor,
    )
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    graph.update_state(
        _config(thread_id),
        {
            "conversation_id": conversation_id,
            "detected_profile": "subscription_recurring",
            "profile_questions": load_profile("subscription_recurring")["suggested_question_order"],
            "current_question_index": 1,
            "prior_schema": _empty_schema(),
            "status": "active",
        },
    )

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "Can you recommend a YouTube video?",
        },
        thread_id=thread_id,
    )

    profile = load_profile("subscription_recurring")
    expected_question = PromptBuilder().build_question_text(profile, "price_per_unit")

    assert state_out["assistant_reply"].startswith(
        "I can help classify and model a startup business idea. "
    )
    assert expected_question in state_out["assistant_reply"]
    assert state_out["current_question_index"] == 1
    assert spy_extractor.calls == []


def test_mid_flow_resume_deep_merges_and_advances() -> None:
    fake_llm = FakeLLMClient(
        structured_responses=[
            {"is_off_topic": False},
            {
                "partial_schema": {
                    "core": {"founding_capital": {"value": 250000, "source": "USER"}},
                },
                "extraction_notes": "ok",
                "confidence": 0.9,
            },
        ]
    )
    graph, _ = _graph(
        router_profile="generic",
        llm=fake_llm,
        extractor=BusinessSchemaExtractor(fake_llm),
    )
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    graph.update_state(
        _config(thread_id),
        {
            "conversation_id": conversation_id,
            "detected_profile": "generic",
            "profile_questions": load_profile("generic")["suggested_question_order"],
            "current_question_index": 1,
            "prior_schema": {
                "core": {"team_size": {"value": 3, "source": "USER"}},
            },
            "status": "active",
        },
    )

    second_turn = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "messages": [
                {"role": "user", "content": "We sell candles", "seq": 0},
                {
                    "role": "assistant",
                    "content": "What is the price per unit? Please provide an amount in USD.",
                    "seq": 1,
                },
                {"role": "user", "content": "$250k in founding capital", "seq": 2},
            ],
            "last_user_message": "$250k in founding capital",
        },
        thread_id=thread_id,
    )

    assert second_turn["new_schema"]["core"]["team_size"]["value"] == 3
    assert second_turn["new_schema"]["core"]["founding_capital"]["value"] == 250000
    assert second_turn["current_question_index"] == 2
    assert second_turn["assistant_reply"] == (
        "How many units per month do you expect to sell in the first month?"
    )
    _assert_english(second_turn["assistant_reply"])


def test_no_question_cap() -> None:
    graph, _ = _graph(
        router_profile="generic",
        extractor=SpyExtractor(result_schema=_empty_schema()),
    )
    conversation_id = uuid4()
    thread_id = str(conversation_id)
    profile_questions = load_profile("generic")["suggested_question_order"] + [
        "customer_segment",
        "team_size",
    ]

    graph.update_state(
        _config(thread_id),
        {
            "conversation_id": conversation_id,
            "detected_profile": "generic",
            "profile_questions": profile_questions,
            "current_question_index": 7,
            "prior_schema": _empty_schema(),
            "status": "active",
        },
    )

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "We have not answered the late question yet.",
        },
        thread_id=thread_id,
    )

    assert len(state_out["profile_questions"]) == 8
    assert state_out["status"] == "active"
    assert state_out["assistant_reply"] == (
        "How many people are on the team today? Please provide a headcount for team_size."
    )
    assert state_out["current_question_index"] == 8
    _assert_english(state_out["assistant_reply"])


def test_finalizes_when_critical_filled() -> None:
    schema = _empty_schema()
    schema["revenue_streams"][0]["price_per_unit"]["value"] = 99
    schema["revenue_streams"][0]["units_per_month_initial"]["value"] = 50
    schema["customer_dynamics"]["acquisition_cost_per_customer"]["value"] = 120
    schema["customer_dynamics"]["monthly_churn_rate"]["value"] = 0.04
    schema["core"]["opex_salaries_monthly"]["value"] = 9000
    graph, _ = _graph(
        router_profile="subscription_recurring",
        extractor=SpyExtractor(result_schema=schema),
    )
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    graph.update_state(
        _config(thread_id),
        {
            "conversation_id": conversation_id,
            "detected_profile": "subscription_recurring",
            "profile_questions": load_profile("subscription_recurring")["suggested_question_order"],
            "current_question_index": 3,
            "prior_schema": schema,
            "status": "active",
        },
    )

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "Here is another detail.",
        },
        thread_id=thread_id,
    )

    assert state_out["status"] == "finalized"
    assert state_out["assistant_reply"].startswith("Profile: Subscription / Recurring Model.")
    assert "Key parameters collected:" in state_out["assistant_reply"]
    _assert_english(state_out["assistant_reply"])


def test_finalizes_when_question_list_is_exhausted() -> None:
    schema = _empty_schema()
    graph, _ = _graph(router_profile="generic", extractor=SpyExtractor(result_schema=schema))
    conversation_id = uuid4()
    thread_id = str(conversation_id)
    profile_questions = load_profile("generic")["suggested_question_order"]

    graph.update_state(
        _config(thread_id),
        {
            "conversation_id": conversation_id,
            "detected_profile": "generic",
            "profile_questions": profile_questions,
            "current_question_index": len(profile_questions),
            "prior_schema": schema,
            "status": "active",
        },
    )

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "No more answers.",
        },
        thread_id=thread_id,
    )

    assert state_out["status"] == "finalized"
    assert state_out["assistant_reply"].startswith("Profile: Generic (fallback).")
    _assert_english(state_out["assistant_reply"])


def test_extraction_failure_is_soft() -> None:
    spy_extractor = SpyExtractor(error=ExtractionError("invalid"))
    graph, _ = _graph(router_profile="generic", extractor=spy_extractor)
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    graph.update_state(
        _config(thread_id),
        {
            "conversation_id": conversation_id,
            "detected_profile": "generic",
            "profile_questions": load_profile("generic")["suggested_question_order"],
            "current_question_index": 1,
            "prior_schema": _empty_schema(),
            "status": "active",
        },
    )

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "It is probably around twenty dollars.",
        },
        thread_id=thread_id,
    )

    assert len(spy_extractor.calls) == 1
    assert state_out["extraction_error"] == "I couldn't fully parse your answer."
    assert state_out["new_schema"] == _empty_schema()
    assert state_out["retry_current_question"] is True
    assert state_out["current_question_index"] == 1
    assert state_out["assistant_reply"].startswith(SOFT_NOTICE_PREFIX)
    assert (
        "What is the price per unit? Please provide an amount in USD."
        in state_out["assistant_reply"]
    )
    _assert_english(state_out["assistant_reply"])


def test_conversational_only_field_skips_extraction() -> None:
    spy_extractor = SpyExtractor(error=AssertionError("extractor should not be called"))
    graph, _ = _graph(router_profile="subscription_recurring", extractor=spy_extractor)
    conversation_id = uuid4()
    thread_id = str(conversation_id)

    graph.update_state(
        _config(thread_id),
        {
            "conversation_id": conversation_id,
            "detected_profile": "subscription_recurring",
            "profile_questions": load_profile("subscription_recurring")["suggested_question_order"],
            "current_question_index": 1,
            "prior_schema": _empty_schema(),
            "status": "active",
        },
    )

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "Small design agencies.",
        },
        thread_id=thread_id,
    )

    assert spy_extractor.calls == []
    assert FIELD_TO_PATH["customer_segment"] is None
    assert state_out["new_schema"] == _empty_schema()
    assert state_out["retry_current_question"] is False
    assert state_out["current_question_index"] == 2
    assert state_out["assistant_reply"] == (
        "What is the recurring payment? Please provide an amount in USD."
    )
    _assert_english(state_out["assistant_reply"])


def test_profile_specific_field_mappings() -> None:
    project_graph, _ = _graph(
        router_profile="project_contract",
        extractor=SpyExtractor(
            result_schema={
                "core": {"team_size": {"value": 12, "source": "USER"}},
                "revenue_streams": [{}],
            }
        ),
    )
    retail_graph, _ = _graph(
        router_profile="transactional_retail",
        extractor=SpyExtractor(
            result_schema={
                "core": {"opex_rent_utilities_monthly": {"value": 3200, "source": "USER"}},
                "revenue_streams": [{}],
            }
        ),
    )

    project_id = uuid4()
    project_thread_id = str(project_id)
    project_graph.update_state(
        _config(project_thread_id),
        {
            "conversation_id": project_id,
            "detected_profile": "project_contract",
            "profile_questions": load_profile("project_contract")["suggested_question_order"],
            "current_question_index": 3,
            "prior_schema": _empty_schema(),
            "status": "active",
        },
    )
    project_out = run_turn(
        project_graph,
        {
            "conversation_id": project_id,
            "last_user_message": "We have twelve people on the team.",
        },
        thread_id=project_thread_id,
    )

    retail_id = uuid4()
    retail_thread_id = str(retail_id)
    retail_graph.update_state(
        _config(retail_thread_id),
        {
            "conversation_id": retail_id,
            "detected_profile": "transactional_retail",
            "profile_questions": load_profile("transactional_retail")["suggested_question_order"],
            "current_question_index": 5,
            "prior_schema": _empty_schema(),
            "status": "active",
        },
    )
    retail_out = run_turn(
        retail_graph,
        {
            "conversation_id": retail_id,
            "last_user_message": "Rent and utilities are about 3200 dollars per month.",
        },
        thread_id=retail_thread_id,
    )

    assert FIELD_TO_PATH["team_size"] == "core.team_size"
    assert project_out["new_schema"]["core"]["team_size"]["value"] == 12
    assert project_out["assistant_reply"] == (
        "What do you spend per month on opex_salaries_monthly? Please provide an amount in USD."
    )
    _assert_english(project_out["assistant_reply"])

    assert FIELD_TO_PATH["opex_rent_utilities_monthly"] == "core.opex_rent_utilities_monthly"
    assert retail_out["new_schema"]["core"]["opex_rent_utilities_monthly"]["value"] == 3200
    assert retail_out["assistant_reply"] == (
        "What do you spend per month on opex_salaries_monthly? Please provide an amount in USD."
    )
    _assert_english(retail_out["assistant_reply"])


def test_profile_completeness_helper() -> None:
    profile = load_profile("project_contract")
    schema = _empty_schema()

    assert is_profile_complete(profile, schema) is False

    schema["revenue_streams"][0]["price_per_unit"]["value"] = 10000
    schema["revenue_streams"][0]["units_per_month_initial"]["value"] = 2
    schema["revenue_streams"][0]["variable_cost_per_unit"]["value"] = 4000
    schema["customer_dynamics"]["acquisition_cost_per_customer"]["value"] = 250
    schema["core"]["opex_salaries_monthly"]["value"] = 15000
    schema["core"]["team_size"]["value"] = 8

    assert is_profile_complete(profile, schema) is True


def test_run_turn_supports_implicit_conversation_id_from_thread_id() -> None:
    graph, _ = _graph(router_profile="generic")
    conversation_id = uuid4()

    state_out = run_turn(
        graph,
        {
            "last_user_message": "We manufacture equipment.",
        },
        thread_id=str(conversation_id),
    )

    assert state_out["conversation_id"] == UUID(str(conversation_id))
    _assert_english(state_out["assistant_reply"])


def test_non_fake_compose_reply_uses_llm_complete() -> None:
    llm = SpyCompleteLLM(
        'Thanks for sharing. Your idea looks closest to the "Generic (fallback)" profile. '
        "Let's clarify the details. What is the price per unit? Please provide an amount in USD."
    )
    graph, _ = _graph(router_profile="generic", llm=llm)
    conversation_id = uuid4()

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "last_user_message": "We sell candles.",
        },
        thread_id=str(conversation_id),
    )

    assert len(llm.complete_calls) == 1
    call = llm.complete_calls[0]
    assert "conversation assistant" in call.system
    assert "Question to ask verbatim" in call.user
    assert "What is the price per unit? Please provide an amount in USD." in call.user
    assert state_out["assistant_reply"] == llm.response_text
    _assert_english(state_out["assistant_reply"])


def test_run_turn_ignores_graph_owned_fields_from_state_input() -> None:
    graph, _ = _graph(router_profile="subscription_recurring")
    conversation_id = uuid4()
    thread_id = str(conversation_id)
    checkpoint_questions = load_profile("subscription_recurring")["suggested_question_order"]

    graph.update_state(
        _config(thread_id),
        {
            "conversation_id": conversation_id,
            "detected_profile": "subscription_recurring",
            "profile_questions": checkpoint_questions,
            "current_question_index": 1,
            "prior_schema": {"core": {"team_size": {"value": 7, "source": "USER"}}},
            "status": "active",
        },
    )

    state_out = run_turn(
        graph,
        {
            "conversation_id": conversation_id,
            "detected_profile": "subscription_recurring",
            "profile_questions": ["customer_segment"],
            "current_question_index": 99,
            "prior_schema": {},
            "status": "finalized",
            "last_user_message": "The price is 20 dollars.",
        },
        thread_id=thread_id,
    )

    assert state_out["detected_profile"] == "subscription_recurring"
    assert state_out["current_question_index"] == 2
    assert state_out["profile_questions"] == checkpoint_questions
    assert state_out["new_schema"]["core"]["team_size"]["value"] == 7
    assert state_out["assistant_reply"] == (
        "What is the recurring payment? Please provide an amount in USD."
    )
    _assert_english(state_out["assistant_reply"])
