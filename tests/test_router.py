import json
from types import SimpleNamespace

from venturescope.llm import FakeLLMClient
from venturescope.llm.tools import ToolCall, ToolTurnResult
from venturescope.router import (
    AnswerKind,
    AnswerOption,
    QuestionKind,
    RouterQuestion,
    RouterResolution,
    RouterResult,
    RouterStepStatus,
    UserAnswer,
    continue_router_dialog,
    start_router_dialog,
)
from venturescope.router.classifier import (
    high_confidence_threshold,
    probs_to_percent_distribution,
    uniform_distribution,
)
from venturescope.router.config import GENERIC_PROFILE_NAME, LABEL_PROB_SMOOTHING
from venturescope.router.profiles import (
    RouterProfile,
    assign_profile_labels,
    build_profile_context,
    load_router_profiles,
)
from venturescope.router.tools import build_tools


def _tool_turn(name: str, args: dict, call_id: str, text: str = "") -> ToolTurnResult:
    tc = ToolCall(id=call_id, name=name, arguments=json.dumps(args))
    return ToolTurnResult(
        text=text,
        tool_calls=[tc],
        assistant_message={
            "role": "assistant",
            "content": text or None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        },
    )


def _classifier_response(label: str) -> object:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                logprobs=SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            token=label,
                            logprob=0.0,
                            top_logprobs=[SimpleNamespace(token=label, logprob=0.0)],
                        )
                    ]
                )
            )
        ]
    )


def test_router_profiles_dynamic_labels_exclude_generic() -> None:
    profiles = load_router_profiles()
    labels = assign_profile_labels(profiles)

    assert GENERIC_PROFILE_NAME not in labels.values()
    assert list(labels) == [chr(ord("A") + index) for index in range(len(profiles))]
    assert set(labels.values()) == {profile.name for profile in profiles}


def test_router_profile_context_uses_routing_signals_without_financial_fields() -> None:
    profiles = load_router_profiles()

    context = build_profile_context(profiles)

    assert "name: subscription_recurring" in context
    assert "display_name: Subscription / Recurring Model" in context
    assert "positive_signals: monthly subscription" in context
    assert "negative_signals: one-time custom project or contract" in context
    assert "required_evidence: customers pay periodically" in context
    assert "terminology_weak_clues:" in context
    assert "critical_parameters" not in context
    assert "sanity_ranges" not in context
    assert "suggested_question_order" not in context
    assert "defaults_hints" not in context


def test_router_profile_defaults_empty_routing() -> None:
    profile = RouterProfile.model_validate(
        {
            "name": "minimal",
            "display_name": "Minimal",
            "description": "Minimal profile.",
        }
    )

    assert profile.terminology == {}
    assert profile.routing.positive_signals == []
    assert profile.routing.negative_signals == []
    assert profile.routing.required_evidence == []
    assert profile.routing.insufficient_evidence_examples == []
    assert profile.routing.default_clarifying_question == ""


def test_router_distribution_sums_to_100() -> None:
    profile_names = ["a", "b", "c"]

    assert sum(uniform_distribution(profile_names).values()) == 100
    distribution = probs_to_percent_distribution({"a": 0.2, "b": 0.7, "c": 0.1}, profile_names)
    assert sum(distribution.values()) == 100
    assert high_confidence_threshold(5, LABEL_PROB_SMOOTHING) == 80


def test_router_session_and_result_serialize_to_json() -> None:
    session = start_router_dialog("B2B SaaS for marketing analytics")
    restored_session = type(session).model_validate_json(session.model_dump_json())
    result = RouterResult(
        selected_profiles=[],
        all_profile_probabilities={},
        dialogue=restored_session.dialogue,
        reasoning="not finished",
    )

    RouterResult.model_validate_json(result.model_dump_json())
    assert restored_session.initial_idea == "B2B SaaS for marketing analytics"


def test_router_tools_include_unresolved_and_typed_questions() -> None:
    tools = {tool.name: tool for tool in build_tools(["subscription_recurring"])}

    assert "submit_unresolved_answer" in tools
    ask_user_schema = tools["ask_user"].parameters
    assert "question_kind" in ask_user_schema["required"]
    assert ask_user_schema["properties"]["question_kind"]["enum"] == [
        "product_context",
        "customer_context",
        "monetization",
        "mixed_model",
        "finish_or_continue",
    ]


def test_missing_openai_key_returns_error_step(monkeypatch) -> None:
    monkeypatch.setattr(
        "venturescope.router.dialog.get_settings",
        lambda: SimpleNamespace(openai_api_key=None),
    )
    session = start_router_dialog("An app for people")

    step = continue_router_dialog(session)

    assert step.status == RouterStepStatus.ERROR
    assert step.error is not None
    assert "OPENAI_API_KEY" in step.error


def test_pending_question_can_render_without_openai_key(monkeypatch) -> None:
    monkeypatch.setattr(
        "venturescope.router.dialog.get_settings",
        lambda: SimpleNamespace(openai_api_key=None),
    )
    session = start_router_dialog("An app for people")
    session.pending_question = RouterQuestion(
        text="What kind of product is it?",
        options=[AnswerOption(id="opt_1", label="Work tool")],
        allow_free_text=True,
    )
    session.pending_tool_call_id = "ask_call"

    step = continue_router_dialog(session)

    assert step.status == RouterStepStatus.QUESTION
    assert step.question is not None
    assert step.question.text == "What kind of product is it?"


def test_router_constructs_default_client_from_llm_layer(monkeypatch) -> None:
    session = start_router_dialog("An app for people")
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "ask_user",
                {
                    "question": "What kind of product is it?",
                    "options": ["Work tool", "Health app"],
                    "question_kind": "product_context",
                    "reason": "A product question is needed first.",
                },
                "call_1",
            )
        ]
    )
    monkeypatch.setattr(
        "venturescope.router.dialog.get_settings",
        lambda: SimpleNamespace(openai_api_key="test-key"),
    )
    monkeypatch.setattr("venturescope.router.dialog.build_llm", lambda _settings: client)

    step = continue_router_dialog(session)

    assert step.status == RouterStepStatus.QUESTION
    assert step.question is not None
    assert step.question.text == "What kind of product is it?"


def test_step_mode_returns_question_from_agent() -> None:
    session = start_router_dialog("An app for people")
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "ask_user",
                {
                    "question": "What kind of product is it?",
                    "options": ["Work tool", "Health app", "Community app"],
                    "question_kind": "product_context",
                    "reason": "A product question is needed first.",
                },
                "call_1",
            )
        ]
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.QUESTION
    assert step.question is not None
    assert step.question.allow_free_text is True
    assert step.question.reason == "A product question is needed first."
    assert step.question.question_kind == QuestionKind.PRODUCT_CONTEXT
    assert step.session.dialogue[-1].question_kind == QuestionKind.PRODUCT_CONTEXT
    assert [option.id for option in step.question.options] == ["opt_1", "opt_2", "opt_3"]


def test_ask_user_uses_default_options_when_options_are_empty() -> None:
    session = start_router_dialog("A product without monetization yet")
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "ask_user",
                {
                    "question": "How will this make money?",
                    "options": [],
                    "question_kind": "monetization",
                    "reason": "Revenue mechanics determine the profile.",
                },
                "call_1",
            )
        ]
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.QUESTION
    assert step.question is not None
    assert step.question.question_kind == QuestionKind.MONETIZATION
    assert [option.label for option in step.question.options] == [
        "Пользователи платят регулярную подписку",
        "Клиент платит разово за настройку или разработку",
        "Оплата идет за объем использования",
        "Доход идет через рекламу или спонсорство",
        "Пока монетизации нет",
        "Схема еще не определена",
    ]


def test_ask_user_uses_default_options_when_options_are_omitted() -> None:
    session = start_router_dialog("A product without monetization yet")
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "ask_user",
                {
                    "question": "Do you want to clarify or finish?",
                    "question_kind": "finish_or_continue",
                    "reason": "The user can stop without a concrete revenue profile.",
                },
                "call_1",
            )
        ]
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.QUESTION
    assert step.question is not None
    assert step.question.question_kind == QuestionKind.FINISH_OR_CONTINUE
    assert [option.label for option in step.question.options] == [
        "Уточнить еще раз",
        "Завершить как схема пока не определена",
    ]


def test_submit_unresolved_answer_completes_without_profile() -> None:
    session = start_router_dialog("A product without monetization yet")
    session.last_distribution = {"subscription_recurring": 45, "project_contract": 35}
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "submit_unresolved_answer",
                {
                    "resolution": "monetization_not_defined",
                    "missing_fields": ["monetization"],
                    "reasoning": "The user has not defined monetization yet.",
                },
                "call_1",
            )
        ]
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert step.result.resolution == RouterResolution.MONETIZATION_NOT_DEFINED
    assert step.result.selected_profiles == []
    assert step.result.agent_confidence is None
    assert step.result.missing_fields == ["monetization"]


def test_step_mode_accepts_option_answer_and_completes() -> None:
    session = start_router_dialog("An app for people")
    profile = next(iter(session.label_to_profile.values()))
    label = next(label for label, name in session.label_to_profile.items() if name == profile)
    session.pending_question = RouterQuestion(
        text="What kind of product is it?",
        options=[
            AnswerOption(id="opt_1", label="Work tool"),
            AnswerOption(id="opt_2", label="Health app"),
        ],
        allow_free_text=True,
    )
    session.pending_tool_call_id = "ask_call"
    session.question_count = 1
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "submit_final_answer",
                {
                    "profiles": [profile],
                    "confidence": 77,
                    "reasoning": "The selected answer points to this profile.",
                },
                "call_1",
            ),
            _tool_turn(
                "classify",
                {"idea": session.initial_idea, "context": "Work tool"},
                "call_2",
            ),
            _tool_turn(
                "submit_final_answer",
                {
                    "profiles": [profile],
                    "confidence": 77,
                    "reasoning": "The selected answer points to this profile.",
                },
                "call_3",
            ),
        ],
        chat_responses=[_classifier_response(label)],
    )

    step = continue_router_dialog(
        session,
        UserAnswer(kind=AnswerKind.OPTION, option_id="opt_1"),
        client=client,
    )

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert step.result.selected_profiles[0].profile_name == profile
    assert step.result.selected_profiles[0].probability == 80
    assert step.result.agent_confidence == 77
    assert step.result.resolution == RouterResolution.RESOLVED
    assert step.result.missing_fields == []
    assert step.session.dialogue[-1].selected_option_id == "opt_1"
    assert step.session.needs_classification is False


def test_step_mode_accepts_free_text_answer_and_completes() -> None:
    session = start_router_dialog("An app for people")
    profile = next(iter(session.label_to_profile.values()))
    label = next(label for label, name in session.label_to_profile.items() if name == profile)
    session.pending_question = RouterQuestion(
        text="What kind of product is it?",
        options=[AnswerOption(id="opt_1", label="Work tool")],
        allow_free_text=True,
    )
    session.pending_tool_call_id = "ask_call"
    session.question_count = 1
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "submit_final_answer",
                {
                    "profiles": [profile],
                    "confidence": 70,
                    "reasoning": "The free-text answer points to this profile.",
                },
                "call_1",
            ),
            _tool_turn(
                "classify",
                {"idea": session.initial_idea, "context": "It helps freelancers plan invoices."},
                "call_2",
            ),
            _tool_turn(
                "submit_final_answer",
                {
                    "profiles": [profile],
                    "confidence": 70,
                    "reasoning": "The free-text answer points to this profile.",
                },
                "call_3",
            ),
        ],
        chat_responses=[_classifier_response(label)],
    )

    step = continue_router_dialog(session, "It helps freelancers plan invoices.", client=client)

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert step.result.agent_confidence == 70
    assert step.result.selected_profiles[0].probability == 80
    assert step.session.dialogue[-1].content == "It helps freelancers plan invoices."


def test_classifier_failure_returns_error_step() -> None:
    session = start_router_dialog("A marketplace for local services")
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "classify",
                {"idea": "A marketplace for local services", "context": ""},
                "call_1",
            )
        ]
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.ERROR
    assert step.error is not None
    assert "Router classifier failed" in step.error
