import json
from types import SimpleNamespace

from venturescope.router import (
    AnswerKind,
    AnswerOption,
    RouterQuestion,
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
from venturescope.router.profiles import assign_profile_labels, load_router_profiles


class FakeClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )
        self._responses = list(responses)

    def _create(self, **_kwargs):
        if not self._responses:
            raise AssertionError("FakeClient received an unexpected call")
        return self._responses.pop(0)


def _tool_call(name: str, args: dict, call_id: str):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _agent_response(*tool_calls):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=list(tool_calls)),
            )
        ]
    )


def _classifier_response(label: str):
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


def test_step_mode_returns_question_from_agent() -> None:
    session = start_router_dialog("An app for people")
    client = FakeClient(
        [
            _agent_response(
                _tool_call(
                    "ask_user",
                    {
                        "question": "What kind of product is it?",
                        "options": ["Work tool", "Health app", "Community app"],
                        "reason": "A product question is needed first.",
                    },
                    "call_1",
                ),
            )
        ]
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.QUESTION
    assert step.question is not None
    assert step.question.allow_free_text is True
    assert step.question.reason == "A product question is needed first."
    assert [option.id for option in step.question.options] == ["opt_1", "opt_2", "opt_3"]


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
    client = FakeClient(
        [
            _agent_response(
                _tool_call(
                    "submit_final_answer",
                    {
                        "profiles": [profile],
                        "confidence": 77,
                        "reasoning": "The selected answer points to this profile.",
                    },
                    "call_1",
                ),
            ),
            _agent_response(
                _tool_call(
                    "classify",
                    {
                        "idea": session.initial_idea,
                        "context": "Work tool",
                    },
                    "call_2",
                ),
            ),
            _classifier_response(label),
            _agent_response(
                _tool_call(
                    "submit_final_answer",
                    {
                        "profiles": [profile],
                        "confidence": 77,
                        "reasoning": "The selected answer points to this profile.",
                    },
                    "call_3",
                ),
            ),
        ]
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
    client = FakeClient(
        [
            _agent_response(
                _tool_call(
                    "submit_final_answer",
                    {
                        "profiles": [profile],
                        "confidence": 70,
                        "reasoning": "The free-text answer points to this profile.",
                    },
                    "call_1",
                ),
            ),
            _agent_response(
                _tool_call(
                    "classify",
                    {
                        "idea": session.initial_idea,
                        "context": "It helps freelancers plan invoices.",
                    },
                    "call_2",
                ),
            ),
            _classifier_response(label),
            _agent_response(
                _tool_call(
                    "submit_final_answer",
                    {
                        "profiles": [profile],
                        "confidence": 70,
                        "reasoning": "The free-text answer points to this profile.",
                    },
                    "call_3",
                ),
            ),
        ]
    )

    step = continue_router_dialog(session, "It helps freelancers plan invoices.", client=client)

    assert step.status == RouterStepStatus.COMPLETE
    assert step.result is not None
    assert step.result.agent_confidence == 70
    assert step.result.selected_profiles[0].probability == 80
    assert step.session.dialogue[-1].content == "It helps freelancers plan invoices."


def test_classifier_failure_returns_error_step() -> None:
    session = start_router_dialog("A marketplace for local services")
    client = FakeClient(
        [
            _agent_response(
                _tool_call(
                    "classify",
                    {
                        "idea": "A marketplace for local services",
                        "context": "",
                    },
                    "call_1",
                ),
            )
        ]
    )

    step = continue_router_dialog(session, client=client)

    assert step.status == RouterStepStatus.ERROR
    assert step.error is not None
    assert "Router classifier failed" in step.error
