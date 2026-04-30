"""LangGraph conversation workflow for routing and schema extraction."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, Protocol, cast
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from venturescope.extraction.errors import ExtractionError
from venturescope.extraction.models import ExtractionRequest, ExtractionResult
from venturescope.extraction.prompts import PromptBuilder
from venturescope.llm.client import LLMClient
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.schema.profiles import load_profile

from .router_adapter import ConversationRouter
from .state import (
    ConversationState,
    field_name_for_path,
    get_schema_path_value,
    is_schema_path_filled,
    question_to_schema_path,
)

SOFT_NOTICE_PREFIX = "I couldn't fully parse that — let's try again. "
PROFILE_CONFIRMATION_OPTIONS = [
    "Yes, use this profile",
    "No, choose another profile",
]


class ExtractorProtocol(Protocol):
    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        """Extract a merged BusinessSchema dictionary from free text."""

        ...


CompiledConversationGraph = CompiledStateGraph[
    ConversationState,
    None,
    ConversationState,
    ConversationState,
]

TURN_INPUT_KEYS = {"conversation_id", "messages", "last_user_message"}


def is_profile_complete(profile: Mapping[str, Any], schema: Mapping[str, Any] | None) -> bool:
    critical_parameters = profile.get("critical_parameters", [])
    if not isinstance(critical_parameters, list):
        return False

    return all(
        isinstance(path, str) and is_schema_path_filled(schema, path)
        for path in critical_parameters
    )


def suggested_answers_for_question(profile: Mapping[str, Any], field_name: str) -> list[str]:
    profile_name = profile.get("name")
    field_name = field_name_for_path(field_name) or field_name

    by_profile: dict[str, dict[str, list[str]]] = {
        "subscription_recurring": {
            "customer_segment": [
                "Small businesses",
                "Enterprise teams",
                "Individual consumers",
                "Creators or professionals",
            ],
            "price_per_unit": ["$10 per month", "$29 per month", "$99 per month"],
            "units_per_month_initial": [
                "100 active subscribers",
                "500 active subscribers",
                "1,000 active subscribers",
            ],
        },
        "marketplace_platform": {
            "price_per_unit": [
                "5% take rate on $100 GMV",
                "10% take rate on $50 GMV",
                "$3 commission per transaction",
            ],
            "units_per_month_initial": [
                "100 transactions per month",
                "1,000 transactions per month",
                "10,000 transactions per month",
            ],
        },
        "project_contract": {
            "price_per_unit": [
                "$5,000 per contract",
                "$15,000 per contract",
                "$50,000 per contract",
            ],
            "units_per_month_initial": [
                "1 contract per month",
                "3 contracts per month",
                "10 contracts per month",
            ],
        },
        "transactional_retail": {
            "price_per_unit": ["$20 average order", "$50 average order", "$100 average order"],
            "units_per_month_initial": [
                "100 transactions per month",
                "1,000 transactions per month",
                "5,000 transactions per month",
            ],
            "variable_cost_per_unit": [
                "$8 cost of goods per transaction",
                "$20 cost of goods per transaction",
                "$50 cost of goods per transaction",
            ],
        },
        "unit_production": {
            "price_per_unit": ["$25 per unit", "$100 per unit", "$500 per unit"],
            "units_per_month_initial": [
                "100 units per month",
                "1,000 units per month",
                "10,000 units per month",
            ],
            "variable_cost_per_unit": ["$10 per unit", "$40 per unit", "$200 per unit"],
        },
    }
    generic: dict[str, list[str]] = {
        "price_per_unit": ["$10 per unit", "$50 per unit", "$200 per unit"],
        "units_per_month_initial": [
            "100 units per month",
            "1,000 units per month",
            "10,000 units per month",
        ],
        "variable_cost_per_unit": ["$5 per unit", "$20 per unit", "$100 per unit"],
        "monthly_churn_rate": ["2% per month", "5% per month", "10% per month"],
        "acquisition_cost_per_customer": [
            "$25 per customer",
            "$100 per customer",
            "$500 per customer",
        ],
        "opex_salaries_monthly": [
            "$5,000 per month",
            "$15,000 per month",
            "$40,000 per month",
        ],
        "opex_rent_utilities_monthly": [
            "$1,000 per month",
            "$5,000 per month",
            "$15,000 per month",
        ],
        "capex_initial": ["$5,000 upfront", "$25,000 upfront", "$100,000 upfront"],
        "founding_capital": [
            "$10,000 available",
            "$50,000 available",
            "$250,000 available",
        ],
        "team_size": ["Solo founder", "2 people", "5 people"],
        "customer_segment": [
            "Small businesses",
            "Consumers",
            "Enterprise teams",
            "Professional users",
        ],
    }

    if isinstance(profile_name, str):
        profile_options = by_profile.get(profile_name, {})
        if field_name in profile_options:
            return profile_options[field_name]

    return generic.get(field_name, [])


def build_graph(
    llm: LLMClient,
    router: ConversationRouter,
    extractor: ExtractorProtocol,
    checkpointer: Any,
) -> CompiledConversationGraph:
    prompt_builder = PromptBuilder()

    def route_if_needed(state: ConversationState) -> dict[str, Any]:
        updates: dict[str, Any] = {
            "assistant_reply": None,
            "suggested_answers": [],
            "new_schema": copy.deepcopy(state.prior_schema),
            "extraction_error": None,
            "retry_current_question": False,
        }

        if state.detected_profile is not None:
            return updates

        if not state.last_user_message:
            return updates

        if state.profile_confirmation_pending:
            confirmation_updates = _handle_profile_confirmation(
                state=state,
                user_text=state.last_user_message,
            )
            if confirmation_updates is not None:
                updates.update(confirmation_updates)
                return updates

        turn = router.advance(state.last_user_message, state.router_session)
        if turn.question_text is not None:
            updates.update(
                {
                    "assistant_reply": turn.question_text,
                    "suggested_answers": list(turn.question_options),
                    "router_session": turn.session_payload,
                }
            )
            return updates

        routing_result = turn.routing_result
        if routing_result is None:
            if turn.resolution is not None:
                updates.update(
                    {
                        "assistant_reply": _build_unresolved_router_reply(
                            resolution=str(getattr(turn.resolution, "value", turn.resolution)),
                            missing_fields=list(turn.missing_fields),
                            reasoning=turn.unresolved_reason,
                        ),
                        "router_session": None,
                        "status": "finalized",
                    }
                )
            return updates

        profile = load_profile(routing_result.profile_name)
        updates.update(
            {
                "assistant_reply": _build_profile_confirmation_question(profile),
                "suggested_answers": PROFILE_CONFIRMATION_OPTIONS,
                "routing_result": routing_result,
                "router_session": None,
                "profile_confirmation_pending": True,
            }
        )
        return updates

    def extract_if_applicable(state: ConversationState) -> dict[str, Any]:
        prior_schema = copy.deepcopy(state.prior_schema)
        updates: dict[str, Any] = {
            "new_schema": prior_schema,
            "extraction_error": None,
            "retry_current_question": False,
        }

        if state.detected_profile is None or state.current_question_index <= 0:
            return updates

        previous_field = _previous_question_field(state)
        if previous_field is None:
            return updates

        focus_path = question_to_schema_path(previous_field)
        if focus_path is None:
            return updates
        focus_field = field_name_for_path(focus_path) or previous_field

        try:
            result = extractor.extract(
                ExtractionRequest(
                    idea_text=state.last_user_message or "",
                    profile_name=state.detected_profile,
                    focus_field=focus_field,
                    prior_schema=prior_schema,
                )
            )
        except ExtractionError:
            updates["extraction_error"] = "I couldn't fully parse your answer."
            updates["new_schema"] = prior_schema
            updates["retry_current_question"] = True
            return updates

        updates["new_schema"] = copy.deepcopy(result.partial_schema)
        return updates

    def decide_stop(state: ConversationState) -> dict[str, Any]:
        if state.detected_profile is None:
            return {"status": state.status}

        profile = load_profile(state.detected_profile)
        schema = _active_schema(state)

        should_finalize = is_profile_complete(profile, schema) or (
            not state.retry_current_question
            and state.current_question_index >= len(state.profile_questions)
        )

        return {"status": "finalized" if should_finalize else "active"}

    def compose_reply(state: ConversationState) -> dict[str, Any]:
        if state.detected_profile is None:
            return {"assistant_reply": state.assistant_reply}

        profile = load_profile(state.detected_profile)
        display_name = _display_name(profile)

        prompt_parts = _build_reply_prompt_parts(
            state=state,
            profile=profile,
            display_name=display_name,
            prompt_builder=prompt_builder,
        )
        reply = _compose_assistant_reply(llm=llm, prompt_parts=prompt_parts)

        if state.extraction_error:
            reply = f"{SOFT_NOTICE_PREFIX}{reply}"

        return {
            "assistant_reply": reply,
            "suggested_answers": _suggested_answers_for_state(state, profile),
        }

    def advance(state: ConversationState) -> dict[str, Any]:
        next_index = state.current_question_index
        if _question_was_asked(state) and not state.retry_current_question:
            next_index += 1

        return {
            "current_question_index": next_index,
            "prior_schema": copy.deepcopy(_active_schema(state)),
            "last_user_message": None,
            "messages": [],
        }

    workflow = StateGraph(ConversationState)
    workflow.add_node("route_if_needed", route_if_needed)
    workflow.add_node("extract_if_applicable", extract_if_applicable)
    workflow.add_node("decide_stop", decide_stop)
    workflow.add_node("compose_reply", compose_reply)
    workflow.add_node("advance", advance)

    workflow.add_edge(START, "route_if_needed")
    workflow.add_edge("route_if_needed", "extract_if_applicable")
    workflow.add_edge("extract_if_applicable", "decide_stop")
    workflow.add_edge("decide_stop", "compose_reply")
    workflow.add_edge("compose_reply", "advance")
    workflow.add_edge("advance", END)

    return workflow.compile(checkpointer=checkpointer)


def run_turn(
    graph: CompiledConversationGraph,
    state_in: Mapping[str, Any] | ConversationState | None,
    thread_id: str,
) -> dict[str, Any]:
    payload = _coerce_state_input(state_in, thread_id)
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    typed_payload = cast(ConversationState, cast(object, payload))
    return cast(dict[str, Any], graph.invoke(typed_payload, config=config))


def _coerce_state_input(
    state_in: Mapping[str, Any] | ConversationState | None,
    thread_id: str,
) -> dict[str, Any]:
    if isinstance(state_in, ConversationState):
        payload = state_in.model_dump(mode="python", exclude_unset=True)
    elif state_in is None:
        payload = {}
    else:
        payload = dict(state_in)

    payload = {key: value for key, value in payload.items() if key in TURN_INPUT_KEYS}

    if "conversation_id" not in payload:
        payload["conversation_id"] = UUID(thread_id)

    return payload


def _active_schema(state: ConversationState) -> dict[str, Any]:
    if isinstance(state.new_schema, dict):
        return state.new_schema
    return state.prior_schema


def _handle_profile_confirmation(
    *,
    state: ConversationState,
    user_text: str,
) -> dict[str, Any] | None:
    answer = _profile_confirmation_answer(user_text)
    if answer == "yes":
        routing_result = state.routing_result
        if routing_result is None:
            return {
                "assistant_reply": (
                    "I lost the proposed profile context. Please describe the revenue model again."
                ),
                "profile_confirmation_pending": False,
                "router_session": None,
            }

        profile = load_profile(routing_result.profile_name)
        return {
            "detected_profile": routing_result.profile_name,
            "profile_questions": list(profile.get("suggested_question_order", [])),
            "profile_confirmation_pending": False,
            "router_session": None,
        }

    if answer == "no":
        return {
            "assistant_reply": ("Understood. Please describe the revenue model that fits better."),
            "suggested_answers": [],
            "routing_result": None,
            "profile_confirmation_pending": False,
            "router_session": None,
        }

    routing_result = state.routing_result
    if routing_result is None:
        return None
    profile = load_profile(routing_result.profile_name)
    return {
        "assistant_reply": _build_profile_confirmation_question(profile),
        "suggested_answers": PROFILE_CONFIRMATION_OPTIONS,
        "profile_confirmation_pending": True,
    }


def _profile_confirmation_answer(text: str) -> str | None:
    normalized = " ".join(text.lower().replace(",", " ").replace(".", " ").split())
    if not normalized:
        return None

    yes_prefixes = (
        "yes",
        "yeah",
        "yep",
        "correct",
        "right",
        "agree",
        "ok",
        "okay",
        "use this",
    )
    no_prefixes = (
        "no",
        "not",
        "wrong",
        "different",
        "choose another",
    )
    if normalized.startswith(yes_prefixes):
        return "yes"
    if normalized.startswith(no_prefixes):
        return "no"
    return None


def _previous_question_field(state: ConversationState) -> str | None:
    previous_index = state.current_question_index - 1
    if previous_index < 0 or previous_index >= len(state.profile_questions):
        return None
    return state.profile_questions[previous_index]


def _reply_question_index(state: ConversationState) -> int:
    if state.retry_current_question and state.current_question_index > 0:
        return state.current_question_index - 1
    return state.current_question_index


def _question_text_for_index(
    *,
    prompt_builder: PromptBuilder,
    profile: Mapping[str, Any],
    profile_questions: list[str],
    question_index: int,
) -> str:
    if question_index < 0 or question_index >= len(profile_questions):
        return "Please share any remaining details that matter for this business."

    field_name = (
        field_name_for_path(profile_questions[question_index]) or profile_questions[question_index]
    )
    return prompt_builder.build_question_text(dict(profile), field_name)


def _suggested_answers_for_state(
    state: ConversationState,
    profile: Mapping[str, Any],
) -> list[str]:
    if state.status == "finalized":
        return []

    question_index = _reply_question_index(state)
    if question_index < 0 or question_index >= len(state.profile_questions):
        return []

    field_name = (
        field_name_for_path(state.profile_questions[question_index])
        or (state.profile_questions[question_index])
    )
    return suggested_answers_for_question(profile, field_name)


def _question_was_asked(state: ConversationState) -> bool:
    if state.detected_profile is None or state.status == "finalized":
        return False

    reply_index = _reply_question_index(state)
    return state.assistant_reply is not None and 0 <= reply_index < len(state.profile_questions)


def _compose_assistant_reply(
    *,
    llm: LLMClient,
    prompt_parts: tuple[str, str, str],
) -> str:
    system_prompt, user_prompt, fallback_reply = prompt_parts
    if isinstance(llm, FakeLLMClient):
        return fallback_reply
    return llm.complete(system_prompt, user_prompt, temperature=0.2)


def _build_reply_prompt_parts(
    *,
    state: ConversationState,
    profile: Mapping[str, Any],
    display_name: str,
    prompt_builder: PromptBuilder,
) -> tuple[str, str, str]:
    if state.status == "finalized":
        summary = _build_finalized_reply(profile, _active_schema(state))
        system_prompt = (
            "You are VentureScope's conversation assistant. Return one concise English "
            "assistant reply only. Keep the exact heading format `Profile:` and summarize "
            "the collected parameters clearly."
        )
        user_prompt = (
            f"Detected profile display name: {display_name}\n"
            f"Collected summary to render:\n{summary}\n\n"
            "Return the final assistant message in English."
        )
        return system_prompt, user_prompt, summary

    if state.current_question_index == 0:
        first_question = _question_text_for_index(
            prompt_builder=prompt_builder,
            profile=profile,
            profile_questions=state.profile_questions,
            question_index=0,
        )
        fallback_reply = (
            f'Thanks for sharing. Your idea looks closest to the "{display_name}" '
            f"profile. Let's clarify the details. {first_question}"
        )
        system_prompt = (
            "You are VentureScope's conversation assistant. Write one English assistant "
            "reply only. Acknowledge the classification and then ask the provided next "
            "question verbatim."
        )
        acknowledgement = (
            f'Your idea looks closest to the "{display_name}" profile. Let\'s clarify the details.'
        )
        user_prompt = (
            f"Profile display name: {display_name}\n"
            f"Classification acknowledgement: {acknowledgement}\n"
            f"Question to ask verbatim: {first_question}\n\n"
            "Return a natural English assistant message that includes both parts."
        )
        return system_prompt, user_prompt, fallback_reply

    reply_index = _reply_question_index(state)
    question_text = _question_text_for_index(
        prompt_builder=prompt_builder,
        profile=profile,
        profile_questions=state.profile_questions,
        question_index=reply_index,
    )
    system_prompt = (
        "You are VentureScope's conversation assistant. Write one concise English "
        "assistant reply only. Ask the provided next question verbatim and do not add any "
        "extra framing."
    )
    user_prompt = (
        f"Profile display name: {display_name}\n"
        f"Question to ask verbatim: {question_text}\n\n"
        "Return exactly the assistant question in English."
    )
    return system_prompt, user_prompt, question_text


def _build_finalized_reply(profile: Mapping[str, Any], schema: Mapping[str, Any]) -> str:
    display_name = _display_name(profile)
    critical_parameters = profile.get("critical_parameters", [])
    bullets: list[str] = []

    if isinstance(critical_parameters, list):
        for raw_path in critical_parameters:
            if not isinstance(raw_path, str):
                continue
            value = get_schema_path_value(schema, raw_path)
            if value is None:
                continue
            if isinstance(value, Mapping) and value.get("value") is None:
                continue
            bullets.append(f"- {_label_for_path(profile, raw_path)}: {_render_value(value)}")

    if not bullets:
        bullets.append("- No structured parameters were collected.")

    return f"Profile: {display_name}. Key parameters collected:\n" + "\n".join(bullets)


def _build_profile_confirmation_question(profile: Mapping[str, Any]) -> str:
    display_name = _display_name(profile)
    return f'I think this is the "{display_name}" profile. Does that look right?'


def _build_unresolved_router_reply(
    *,
    resolution: str,
    missing_fields: list[str],
    reasoning: str | None,
) -> str:
    label = resolution.replace("_", " ")
    reply = f"Revenue model not resolved: {label}."
    if missing_fields:
        reply += f" Missing fields: {', '.join(missing_fields)}."
    if reasoning:
        reply += f" {reasoning}"
    return reply


def _label_for_path(profile: Mapping[str, Any], path: str) -> str:
    field_name = field_name_for_path(path)
    if field_name is None:
        return path

    terminology = profile.get("terminology", {})
    if isinstance(terminology, Mapping):
        term = terminology.get(field_name)
        if isinstance(term, str):
            return term

    return field_name.replace("_", " ")


def _render_value(value: Any) -> str:
    if isinstance(value, Mapping) and "value" in value:
        raw_value = value.get("value")
        unit = value.get("unit")
        if isinstance(unit, str) and unit:
            return f"{raw_value} {unit}"
        return str(raw_value)
    return str(value)


def _display_name(profile: Mapping[str, Any]) -> str:
    display_name = profile.get("display_name")
    if isinstance(display_name, str) and display_name:
        return display_name

    name = profile.get("name")
    if isinstance(name, str) and name:
        return name

    return "Unknown"


__all__ = [
    "CompiledConversationGraph",
    "SOFT_NOTICE_PREFIX",
    "TURN_INPUT_KEYS",
    "build_graph",
    "is_profile_complete",
    "run_turn",
    "suggested_answers_for_question",
]
