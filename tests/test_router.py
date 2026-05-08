import json
from types import SimpleNamespace

from venturescope.conversation.intake import OFF_TOPIC_REDIRECT_REPLY
from venturescope.conversation.router_adapter import SchemaDialogRouter, _turn_from_result
from venturescope.llm import FakeLLMClient
from venturescope.llm.tools import ToolCall, ToolTurnResult
from venturescope.router import (
    AnswerKind,
    AnswerOption,
    ProfileMatch,
    QuestionKind,
    RouterQuestion,
    RouterResolution,
    RouterResult,
    RouterStepStatus,
    UserAnswer,
    continue_router_dialog,
    start_router_dialog,
)
from venturescope.router.app import _missing_fields_label, _resolution_label
from venturescope.router.classifier import (
    high_confidence_threshold,
    probs_to_percent_distribution,
    uniform_distribution,
)
from venturescope.router.config import GENERIC_PROFILE_NAME, LABEL_PROB_SMOOTHING
from venturescope.router.dialog import _RelevanceCheck
from venturescope.router.evidence import RevenueEvidence, extract_revenue_evidence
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


def _evidence(
    *,
    product_known: bool = True,
    monetization_known: bool = True,
    user_says_monetization_unknown: bool = False,
    user_says_no_monetization: bool = False,
    user_wants_to_stop: bool = False,
    missing_fields: list[str] | None = None,
) -> RevenueEvidence:
    return RevenueEvidence(
        product_known=product_known,
        monetization_known=monetization_known,
        user_says_monetization_unknown=user_says_monetization_unknown,
        user_says_no_monetization=user_says_no_monetization,
        user_wants_to_stop=user_wants_to_stop,
        missing_fields=missing_fields
        if missing_fields is not None
        else ([] if monetization_known or user_says_no_monetization else ["monetization"]),
    )


def _relevance(is_relevant: bool = True) -> _RelevanceCheck:
    return _RelevanceCheck(is_relevant=is_relevant)


def _profile_scores(session, primary_profile: str, primary_score: int = 80) -> list[dict]:
    other_score = (100 - primary_score) / (len(session.label_to_profile) - 1)
    return [
        {
            "profile_name": profile,
            "score": primary_score if profile == primary_profile else other_score,
        }
        for profile in session.label_to_profile.values()
    ]


def _tool_message_content(session, tool_call_id: str) -> str:
    for message in session.messages:
        if message.get("role") == "tool" and message.get("tool_call_id") == tool_call_id:
            return str(message.get("content", ""))
    raise AssertionError(f"tool message not found: {tool_call_id}")


def _system_messages(session) -> list[str]:
    return [
        str(message.get("content", ""))
        for message in session.messages
        if message.get("role") == "system"
    ]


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


def test_router_app_resolution_labels() -> None:
    assert _resolution_label(RouterResolution.MONETIZATION_NOT_DEFINED) == (
        "Monetization not defined"
    )
    assert _resolution_label(RouterResolution.OUT_OF_TAXONOMY) == (
        "Outside current revenue taxonomy"
    )
    assert _missing_fields_label(["monetization", "pricing"]) == ["monetization", "pricing"]


def test_router_turn_from_unresolved_result_is_not_generic_or_error() -> None:
    result = RouterResult(
        selected_profiles=[],
        all_profile_probabilities={"subscription_recurring": 55, "project_contract": 45},
        reasoning="Product is described, but monetization is not defined.",
        resolution=RouterResolution.MONETIZATION_NOT_DEFINED,
        missing_fields=["monetization"],
    )

    turn = _turn_from_result(result)

    assert turn.routing_result is None
    assert turn.resolution == RouterResolution.MONETIZATION_NOT_DEFINED
    assert turn.missing_fields == ("monetization",)
    assert turn.unresolved_reason == result.reasoning
    assert turn.raw is not None
    assert turn.raw["selected_profiles"] == []
    assert "generic" not in json.dumps(turn.raw)


def test_router_turn_from_resolved_result_preserves_selected_profile() -> None:
    result = RouterResult(
        selected_profiles=[
            ProfileMatch(profile_name="subscription_recurring", probability=82),
        ],
        all_profile_probabilities={"subscription_recurring": 82, "project_contract": 18},
        agent_confidence=82,
        reasoning="Customers pay a recurring subscription.",
        resolution=RouterResolution.RESOLVED,
        missing_fields=[],
    )

    turn = _turn_from_result(result)

    assert turn.routing_result is not None
    assert turn.routing_result.profile_name == "subscription_recurring"
    assert turn.routing_result.confidence == 0.82
    assert turn.routing_result.rationale == result.reasoning
    assert turn.resolution == RouterResolution.RESOLVED


def test_router_turn_from_empty_resolved_result_soft_redirects() -> None:
    result = RouterResult(
        selected_profiles=[],
        all_profile_probabilities={},
        reasoning="Router stopped before any concrete classification was available.",
        resolution=RouterResolution.RESOLVED,
        missing_fields=[],
        error="Router stopped before any concrete classification was available.",
    )

    turn = _turn_from_result(result)

    assert turn.routing_result is None
    assert turn.question_text == OFF_TOPIC_REDIRECT_REPLY
    assert turn.question_options == ()
    assert turn.session_payload is None


def test_schema_dialog_router_returns_unresolved_turn_without_generic_fallback() -> None:
    router = SchemaDialogRouter(
        client=FakeLLMClient(
            tool_turn_responses=[
                _tool_turn(
                    "submit_unresolved_answer",
                    {
                        "resolution": "monetization_not_defined",
                        "missing_fields": ["monetization"],
                        "reasoning": "Product is described, but monetization is not defined.",
                    },
                    "call_1",
                )
            ]
        )
    )

    turn = router.advance("A productivity tool, monetization is not defined yet.", None)

    assert turn.routing_result is None
    assert turn.question_text is None
    assert turn.session_payload is None
    assert turn.resolution == RouterResolution.MONETIZATION_NOT_DEFINED
    assert turn.missing_fields == ("monetization",)
    assert turn.raw is not None
    assert turn.raw["selected_profiles"] == []
    assert "generic" not in json.dumps(turn.raw)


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
    submit_schema = tools["submit_final_answer"].parameters
    assert submit_schema["required"] == ["reasoning"]
    assert "reasoning" in submit_schema["properties"]
    assert "profiles" not in submit_schema["properties"]
    assert "confidence" not in submit_schema["properties"]


def test_extract_revenue_evidence_detects_missing_monetization() -> None:
    session = start_router_dialog("бот собирает посты из каналов, суммаризирует и постит в канал")
    client = FakeLLMClient(
        structured_responses=[_evidence(monetization_known=False, missing_fields=["monetization"])]
    )

    evidence = extract_revenue_evidence(session, client)

    assert evidence.product_known is True
    assert evidence.monetization_known is False
    assert "monetization" in evidence.missing_fields


def test_extract_revenue_evidence_detects_subscription() -> None:
    session = start_router_dialog("пользователи платят ежемесячную подписку")
    client = FakeLLMClient(structured_responses=[_evidence(monetization_known=True)])

    evidence = extract_revenue_evidence(session, client)

    assert evidence.monetization_known is True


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
        "Customers pay a recurring subscription",
        "Customers pay once for setup or development",
        "Customers pay based on usage volume",
        "Revenue comes from ads or sponsorships",
        "There is no monetization yet",
        "The monetization model is not decided yet",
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
        "Ask one more clarification",
        "Finish as monetization not decided",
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


def test_classify_is_blocked_when_monetization_is_missing() -> None:
    session = start_router_dialog("бот - ai суммаризатор")
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "classify",
                {"idea": "бот - ai суммаризатор", "context": ""},
                "call_1",
            ),
            _tool_turn(
                "ask_user",
                {
                    "question": "How will this make money?",
                    "options": [],
                    "question_kind": "monetization",
                    "reason": "Revenue mechanics are missing.",
                },
                "call_2",
            ),
        ],
        structured_responses=[_relevance(), _evidence(monetization_known=False)],
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.QUESTION
    assert step.question is not None
    assert step.question.question_kind == QuestionKind.MONETIZATION
    tool_result = json.loads(_tool_message_content(step.session, "call_1"))
    assert tool_result["status"] == "blocked"
    assert tool_result["reason"] == "monetization_missing"
    assert tool_result["next_action"] == "ask_user"
    assert any(
        "question_kind='monetization'" in message for message in _system_messages(step.session)
    )


def test_submit_final_answer_is_blocked_when_monetization_is_missing() -> None:
    session = start_router_dialog("бот - ai суммаризатор")
    profile = next(iter(session.label_to_profile.values()))
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "submit_final_answer",
                {
                    "profiles": [profile],
                    "confidence": 85,
                    "reasoning": "The product looks like a SaaS bot.",
                },
                "call_1",
            ),
            _tool_turn(
                "ask_user",
                {
                    "question": "How will this make money?",
                    "options": [],
                    "question_kind": "monetization",
                    "reason": "A resolved answer needs revenue mechanics.",
                },
                "call_2",
            ),
        ],
        structured_responses=[_relevance(), _evidence(monetization_known=False)],
    )

    step = continue_router_dialog(session, client=client)

    assert step.result is None
    assert step.status == RouterStepStatus.QUESTION
    assert step.question is not None
    assert step.question.question_kind == QuestionKind.MONETIZATION
    assert "Protocol error: revenue mechanics are missing" in _tool_message_content(
        step.session, "call_1"
    )
    assert any(
        "question_kind='monetization'" in message for message in _system_messages(step.session)
    )


def test_submit_final_answer_ignores_legacy_profiles() -> None:
    session = start_router_dialog("SaaS with monthly subscription")
    session.last_distribution = {
        "subscription_recurring": 80,
        "project_contract": 5,
        "marketplace_platform": 5,
        "transactional_retail": 5,
        "unit_production": 5,
    }
    session.needs_classification = False
    session.question_count = 1
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "submit_final_answer",
                {
                    "profiles": ["project_contract"],
                    "confidence": 99,
                    "reasoning": "Resolved from classifier distribution.",
                },
                "call_1",
            )
        ],
        structured_responses=[_evidence(monetization_known=True)],
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert [profile.profile_name for profile in step.result.selected_profiles] == [
        "subscription_recurring"
    ]
    assert step.result.agent_confidence == 80


def test_submit_final_answer_uses_top_two_for_diffuse_distribution() -> None:
    session = start_router_dialog("Business with explicit paid revenue")
    session.last_distribution = {
        "subscription_recurring": 45,
        "project_contract": 40,
        "marketplace_platform": 5,
        "transactional_retail": 5,
        "unit_production": 5,
    }
    session.needs_classification = False
    session.question_count = 1
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "submit_final_answer",
                {"reasoning": "Resolved from a diffuse classifier distribution."},
                "call_1",
            )
        ],
        structured_responses=[_evidence(monetization_known=True)],
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert [profile.profile_name for profile in step.result.selected_profiles] == [
        "subscription_recurring",
        "project_contract",
    ]
    assert step.result.agent_confidence == 85


def test_submit_final_answer_without_distribution_returns_unresolved() -> None:
    session = start_router_dialog("Business with explicit paid revenue")
    session.needs_classification = False
    session.question_count = 1
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "submit_final_answer",
                {"reasoning": "Agent tried to finish without distribution."},
                "call_1",
            )
        ],
        structured_responses=[
            _evidence(monetization_known=True),
            _evidence(monetization_known=True),
        ],
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert step.result.selected_profiles == []
    assert step.result.agent_confidence is None
    assert step.result.resolution == RouterResolution.INSUFFICIENT_INFORMATION


def test_product_only_followup_asks_monetization_instead_of_resolved_profile() -> None:
    session = start_router_dialog("бот - ai суммаризатор")
    session.pending_question = RouterQuestion(
        text="What does the product do?",
        options=[AnswerOption(id="opt_1", label="Summarizes posts from channels")],
        allow_free_text=True,
        question_kind=QuestionKind.PRODUCT_CONTEXT,
    )
    session.pending_tool_call_id = "ask_call"
    session.question_count = 1
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "classify",
                {
                    "idea": session.initial_idea,
                    "context": "It summarizes posts from channels and posts to a channel.",
                },
                "call_1",
            ),
            _tool_turn(
                "ask_user",
                {
                    "question": "How will this make money?",
                    "options": [],
                    "question_kind": "monetization",
                    "reason": "Revenue mechanics are required before classification.",
                },
                "call_2",
            ),
        ],
        structured_responses=[_relevance(), _evidence(monetization_known=False)],
    )

    step = continue_router_dialog(
        session,
        "It summarizes posts from channels and posts to a channel.",
        client=client,
    )

    assert step.result is None
    assert step.status == RouterStepStatus.QUESTION
    assert step.question is not None
    assert step.question.question_kind == QuestionKind.MONETIZATION
    assert all(
        "subscription_recurring" not in str(message.get("content", ""))
        for message in step.session.messages
        if message.get("role") == "tool"
    )


def test_classify_is_blocked_when_monetization_is_not_defined() -> None:
    session = start_router_dialog("бот суммаризирует каналы, схема еще не определена")
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "classify",
                {"idea": session.initial_idea, "context": ""},
                "call_1",
            ),
            _tool_turn(
                "submit_unresolved_answer",
                {
                    "resolution": "monetization_not_defined",
                    "missing_fields": ["monetization"],
                    "reasoning": "The user has not defined monetization.",
                },
                "call_2",
            ),
        ],
        structured_responses=[
            _evidence(
                monetization_known=False,
                user_says_monetization_unknown=True,
                missing_fields=["monetization"],
            )
        ],
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert step.result.resolution == RouterResolution.MONETIZATION_NOT_DEFINED
    assert step.result.selected_profiles == []
    tool_result = json.loads(_tool_message_content(step.session, "call_1"))
    assert tool_result["reason"] == "monetization_not_defined"
    assert tool_result["resolution"] == "monetization_not_defined"
    assert any(
        "resolution='monetization_not_defined'" in message
        for message in _system_messages(step.session)
    )


def test_classify_is_blocked_when_user_says_no_monetization() -> None:
    session = start_router_dialog("бот суммаризирует каналы, пока монетизации нет")
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "classify",
                {"idea": session.initial_idea, "context": ""},
                "call_1",
            ),
            _tool_turn(
                "submit_unresolved_answer",
                {
                    "resolution": "out_of_taxonomy",
                    "missing_fields": [],
                    "reasoning": "The user says there is no monetization.",
                },
                "call_2",
            ),
        ],
        structured_responses=[
            _evidence(
                monetization_known=False,
                user_says_no_monetization=True,
                missing_fields=[],
            )
        ],
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert step.result.resolution == RouterResolution.OUT_OF_TAXONOMY
    assert step.result.selected_profiles == []
    tool_result = json.loads(_tool_message_content(step.session, "call_1"))
    assert tool_result["reason"] == "no_monetization"
    assert tool_result["resolution"] == "out_of_taxonomy"
    assert any(
        "resolution='out_of_taxonomy'" in message for message in _system_messages(step.session)
    )


def test_step_mode_accepts_option_answer_and_completes() -> None:
    session = start_router_dialog("An app for people")
    profile = next(iter(session.label_to_profile.values()))
    session.pending_question = RouterQuestion(
        text="What kind of product is it?",
        options=[
            AnswerOption(id="opt_1", label="Work tool paid by monthly subscription"),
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
                {
                    "idea": session.initial_idea,
                    "context": "Work tool paid by monthly subscription",
                    "profile_scores": _profile_scores(session, profile),
                    "reasoning": "The selected answer points to this profile.",
                },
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
        structured_responses=[
            _relevance(),
            _evidence(monetization_known=True),
            _evidence(monetization_known=True),
            _evidence(monetization_known=True),
        ],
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
    assert step.result.agent_confidence == 80
    assert step.result.resolution == RouterResolution.RESOLVED
    assert step.result.missing_fields == []
    assert step.session.dialogue[-1].selected_option_id == "opt_1"
    assert step.session.needs_classification is False


def test_step_mode_accepts_free_text_answer_and_completes() -> None:
    session = start_router_dialog("An app for people")
    profile = next(iter(session.label_to_profile.values()))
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
                {
                    "idea": session.initial_idea,
                    "context": (
                        "It helps freelancers plan invoices and customers pay a "
                        "monthly subscription."
                    ),
                    "profile_scores": _profile_scores(session, profile),
                    "reasoning": "The free-text answer points to this profile.",
                },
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
        structured_responses=[
            _relevance(),
            _evidence(monetization_known=True),
            _evidence(monetization_known=True),
            _evidence(monetization_known=True),
        ],
    )

    step = continue_router_dialog(
        session,
        "It helps freelancers plan invoices and customers pay a monthly subscription.",
        client=client,
    )

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert step.result.agent_confidence == 80
    assert step.result.selected_profiles[0].probability == 80
    assert (
        step.session.dialogue[-1].content
        == "It helps freelancers plan invoices and customers pay a monthly subscription."
    )


def test_agent_failure_after_classify_returns_error_step() -> None:
    session = start_router_dialog("A marketplace for local services charging commission")
    # Provide a classify turn but no follow-up agent response so the LLM client
    # raises on the next turn, exercising the error-step path.
    client = FakeLLMClient(
        tool_turn_responses=[
            _tool_turn(
                "classify",
                {
                    "idea": "A marketplace for local services charging commission",
                    "profile_scores": [],
                    "reasoning": "test",
                },
                "call_1",
            )
        ],
        structured_responses=[_evidence(monetization_known=True)],
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.ERROR
    assert step.error is not None
