"""Dialog controller for the independent router module."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from venturescope.config import get_settings
from venturescope.llm.client import LLMClient
from venturescope.llm.factory import build_llm
from venturescope.llm.tools import ToolCall
from venturescope.observability.logging import get_logger
from venturescope.planner.agent import planner_event_emitter
from venturescope.router.agent import run_agent_turn
from venturescope.router.classifier import (
    probs_to_percent_distribution,
    route_reasoning,
)
from venturescope.router.config import (
    DEFAULT_AGENT_MODEL,
    DEFAULT_CLASSIFIER_MODEL,
    DEFAULT_MAX_QUESTIONS,
    HIGH_CONFIDENCE_THRESHOLD_PCT,
    MAX_SELECTED_PROFILES,
)
from venturescope.router.evidence import extract_revenue_evidence
from venturescope.router.models import (
    AnswerKind,
    AnswerOption,
    DialogueTurn,
    ProfileMatch,
    QuestionKind,
    RouterQuestion,
    RouterResolution,
    RouterResult,
    RouterSession,
    RouterStep,
    RouterStepStatus,
    UserAnswer,
)
from venturescope.router.profiles import (
    assign_profile_labels,
    build_profile_context,
    load_router_profiles,
)
from venturescope.router.prompts import build_system_prompt
from venturescope.router.tool_args import (
    AskOpenArgs,
    AskUserArgs,
    ClassifyArgs,
    SubmitFinalAnswerArgs,
    SubmitUnresolvedArgs,
)
from venturescope.router.tools import build_tools

OPENAI_API_KEY_ERROR = (
    "OpenAI API key is not configured. Set OPENAI_API_KEY in the environment "
    "or in the project .env file, or pass an LLM/OpenAI-compatible client."
)

logger = get_logger(__name__)


class _RelevanceCheck(BaseModel):
    is_relevant: bool


def _check_answer_on_topic(
    question: RouterQuestion,
    answer_text: str,
    client: LLMClient,
) -> bool:
    """Return False if the user's reply is off-topic and not an answer to the question."""
    if not answer_text.strip():
        return False
    try:
        result = client.structured(
            "You decide whether a user's reply answers a specific classification question.\n"
            "Return is_relevant=true only if the reply provides information that directly "
            "addresses what was asked (revenue mechanics, product description, or customer "
            "segment).\n"
            "Return is_relevant=false if the reply is a question about business advice, "
            "costs, regulations, or anything unrelated to the asked question.",
            f"Question: {question.text}\nUser reply: {answer_text}",
            _RelevanceCheck,
            temperature=0.0,
        )
        return result.is_relevant
    except Exception:
        return True  # Fail open


def _check_question_is_classification(question_text: str, client: LLMClient) -> bool:
    """Return False if the agent's question is not a classification question."""
    try:
        result = client.structured(
            "You decide whether a question is a revenue model classification question.\n"
            "Return is_relevant=true if the question asks about: how customers pay, "
            "what the product does, or who the customers are — anything that helps "
            "distinguish between revenue profiles.\n"
            "Return is_relevant=false if the question asks what the user wants to know, "
            "what aspect they are interested in, or is a general business support question.",
            f"Question: {question_text}",
            _RelevanceCheck,
            temperature=0.0,
        )
        return result.is_relevant
    except Exception:
        return True  # Fail open


def _inject_off_topic_redirect(session: RouterSession, question: RouterQuestion) -> None:
    session.question_count = max(0, session.question_count - 1)
    session.needs_classification = False
    session.messages.append(
        {
            "role": "system",
            "content": (
                f"The user did not answer the classification question: '{question.text}'. "
                "Re-ask this question. Do not call classify yet."
            ),
        }
    )


def _inject_context_anchor(session: RouterSession) -> None:
    remaining = session.max_questions - session.question_count
    session.messages.append(
        {
            "role": "system",
            "content": (
                f"Goal: classify revenue model. Questions remaining: {remaining}. "
                "Ask only classification questions (revenue mechanics, product, customers). "
                "All user-facing question text, option labels, and reasons must be English."
            ),
        }
    )


def start_router_dialog(
    initial_idea: str,
    *,
    max_questions: int = DEFAULT_MAX_QUESTIONS,
    agent_model: str = DEFAULT_AGENT_MODEL,
    classifier_model: str = DEFAULT_CLASSIFIER_MODEL,
) -> RouterSession:
    profiles = load_router_profiles()
    label_to_profile = assign_profile_labels(profiles)
    profile_context = build_profile_context(profiles)
    system_prompt = build_system_prompt(
        profile_context=profile_context,
        profile_names=list(label_to_profile.values()),
        profile_count=len(label_to_profile),
        max_questions=max_questions,
    )
    tools = build_tools(list(label_to_profile.values()))
    logger.info("router dialog started")
    logger.info("router profiles loaded: {}", label_to_profile)
    return RouterSession(
        initial_idea=initial_idea,
        label_to_profile=label_to_profile,
        profile_context=profile_context,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_idea},
        ],
        tools=tools,
        dialogue=[DialogueTurn(role="user", content=initial_idea)],
        max_questions=max_questions,
        agent_model=agent_model,
        classifier_model=classifier_model,
    )


def continue_router_dialog(
    session: RouterSession,
    user_answer: UserAnswer | str | None = None,
    *,
    client: Any | None = None,
) -> RouterStep:
    session = _mutable_session_copy(session)

    pending_q: RouterQuestion | None = None
    raw_answer_text: str = ""

    if session.pending_question is not None:
        if user_answer is None:
            return RouterStep(
                status=RouterStepStatus.QUESTION,
                session=session,
                question=session.pending_question,
            )
        pending_q = session.pending_question
        raw_answer_text = (
            user_answer
            if isinstance(user_answer, str)
            else (getattr(user_answer, "text", "") or "")
        )
        if not raw_answer_text and isinstance(user_answer, UserAnswer):
            selected_option_id = user_answer.option_id or ""
            raw_answer_text = next(
                (option.label for option in pending_q.options if option.id == selected_option_id),
                "",
            )
        answer_step = _record_user_answer(session, user_answer)
        if answer_step is not None:
            return answer_step

    try:
        llm_client = _llm_client(client)
    except RuntimeError as exc:
        return _error_step(session, str(exc))

    # Layer 3: pre-filter off-topic answers
    if pending_q is not None and not _check_answer_on_topic(pending_q, raw_answer_text, llm_client):
        logger.info(
            "router answer off-topic, injecting redirect",
            question_kind=pending_q.question_kind.value if pending_q.question_kind else "",
        )
        _inject_off_topic_redirect(session, pending_q)

    # Layer 4: context anchor before every agent call sequence
    _inject_context_anchor(session)

    while session.iteration_count < session.max_iterations:
        session.iteration_count += 1
        logger.info("router agent call started; iteration={}", session.iteration_count)
        _emit_status(f"🧭 router thinking (step {session.iteration_count})")
        try:
            agent_turn = run_agent_turn(session, llm_client)
        except Exception as exc:  # pragma: no cover - depends on OpenAI runtime.
            logger.exception("router agent call failed")
            return _error_step(session, str(exc))

        if agent_turn.text:
            logger.info(
                "router agent produced text",
                iteration=session.iteration_count,
                text_length=len(agent_turn.text),
            )

        if not agent_turn.tool_calls:
            result = _fallback_final(
                session,
                (
                    "Agent finished without submitting answer; derived profiles from "
                    "last classification if available."
                ),
            )
            return RouterStep(status=RouterStepStatus.COMPLETE, session=session, result=result)

        session.messages.append(agent_turn.assistant_message)
        for tool_call in agent_turn.tool_calls:
            try:
                step = _handle_tool_call(session, llm_client, tool_call)
            except ValueError as exc:
                logger.exception("router tool arguments parse failed")
                return _error_step(session, str(exc))
            except Exception as exc:
                logger.exception("router tool execution failed")
                return _error_step(session, str(exc))
            if step is not None:
                return step

    result = _fallback_final(
        session,
        "Max iterations reached; derived profiles from last classification if available.",
    )
    return RouterStep(status=RouterStepStatus.COMPLETE, session=session, result=result)


def run_router_dialog(
    initial_idea: str,
    answer_provider: Callable[[RouterQuestion], UserAnswer | str],
    *,
    max_questions: int = DEFAULT_MAX_QUESTIONS,
    client: Any | None = None,
) -> RouterResult:
    session = start_router_dialog(initial_idea, max_questions=max_questions)
    try:
        llm_client = _llm_client(client)
    except RuntimeError as exc:
        error_step = _error_step(session, str(exc))
        if error_step.result is None:  # pragma: no cover - _error_step always sets result.
            raise AssertionError("_error_step returned no result") from exc
        return error_step.result

    while True:
        step = continue_router_dialog(session, client=llm_client)
        session = step.session
        if step.result is not None:
            return step.result
        if step.question is None:
            return RouterResult(
                dialogue=session.dialogue,
                reasoning="Router stopped without a question or final result.",
                error="Router stopped without a question or final result.",
            )

        answer = answer_provider(step.question)
        step = continue_router_dialog(session, answer, client=llm_client)
        session = step.session
        if step.result is not None:
            return step.result


def _llm_client(client: Any | None) -> LLMClient:
    """Return the provided client or construct one from loaded project settings."""
    if client is not None:
        return client  # type: ignore[return-value]

    settings = get_settings()
    if not getattr(settings, "fake_llm", False) and not settings.openai_api_key:
        raise RuntimeError(OPENAI_API_KEY_ERROR)
    return build_llm(settings)


def _mutable_session_copy(session: RouterSession) -> RouterSession:
    return session.model_copy(
        update={
            "messages": list(session.messages),
            "dialogue": list(session.dialogue),
        }
    )


def _emit_status(message: str) -> None:
    """Push a router-stage status message to the live UI status line.

    Uses the same context-var channel as the planner so the user sees one
    continuous stream of agent activity across routing → planning.
    """
    emitter = planner_event_emitter.get()
    if emitter is None:
        return
    try:
        emitter(message)
    except Exception:
        pass


def _handle_tool_call(
    session: RouterSession,
    client: LLMClient,
    tool_call: ToolCall,
) -> RouterStep | None:
    raw_args = tool_call.parsed_arguments()
    name = tool_call.name

    if name == "classify":
        # Gate first: classify is blocked if monetization evidence is missing,
        # regardless of args quality. This preserves the pre-Pydantic invariant
        # and matches existing test contracts.
        if _block_classify_without_revenue_evidence(session, client, tool_call.id):
            return None
        validated = _validate_tool_args(session, tool_call.id, name, raw_args, ClassifyArgs)
        if validated is None:
            return None
        args = validated.model_dump()
        result = _classification_result_from_agent_args(session, args)
        session.last_distribution = result["distribution"]
        session.needs_classification = False
        logger.info(
            "router classify: scores={}",
            args.get("profile_scores"),
        )
        top = (
            max(session.last_distribution.items(), key=lambda kv: kv[1])
            if session.last_distribution
            else None
        )
        if top is not None:
            _emit_status(f"📊 router scoring → {top[0]} {top[1]}%")
        else:
            _emit_status("📊 router scoring profiles")
        _append_tool_result(session, tool_call.id, json.dumps(result, ensure_ascii=False))
        return None

    if name == "ask_user":
        validated = _validate_tool_args(session, tool_call.id, name, raw_args, AskUserArgs)
        if validated is None:
            return None
        _emit_status("❓ router preparing a clarifying question")
        return _handle_ask_user(session, client, tool_call.id, validated.model_dump())

    if name == "ask_open":
        validated = _validate_tool_args(session, tool_call.id, name, raw_args, AskOpenArgs)
        if validated is None:
            return None
        _emit_status("❓ router preparing a clarifying question")
        return _handle_ask_open(session, client, tool_call.id, validated.model_dump())

    if name == "submit_unresolved_answer":
        validated = _validate_tool_args(session, tool_call.id, name, raw_args, SubmitUnresolvedArgs)
        if validated is None:
            return None
        _emit_status("⚠ router unable to resolve — submitting")
        return _handle_submit_unresolved(session, validated.model_dump())

    if name == "submit_final_answer":
        if _block_submit_final_without_revenue_evidence(session, client, tool_call.id):
            return None
        if session.needs_classification:
            _append_tool_result(
                session,
                tool_call.id,
                (
                    "Protocol error: call classify with the current idea and all "
                    "user-confirmed context before submitting the final answer."
                ),
            )
            session.messages.append(
                {
                    "role": "system",
                    "content": (
                        "Before submit_final_answer, call classify with the current "
                        "idea and any user-confirmed context. Then submit the final "
                        "answer using that latest distribution."
                    ),
                }
            )
            return None
        if session.question_count == 0:
            _append_tool_result(
                session,
                tool_call.id,
                (
                    "Protocol error: at least one clarifying question must be asked "
                    "before submitting the final answer."
                ),
            )
            session.messages.append(
                {
                    "role": "system",
                    "content": (
                        "You must ask the user at least one clarifying question via "
                        "ask_user before submitting the final answer."
                    ),
                }
            )
            return None
        validated = _validate_tool_args(
            session, tool_call.id, name, raw_args, SubmitFinalAnswerArgs
        )
        if validated is None:
            return None
        _emit_status("✅ router resolved profile")
        return _handle_submit_final(session, client, validated.model_dump())

    logger.error("router unknown tool: {}", name)
    _append_tool_result(session, tool_call.id, f"Error: unknown tool '{name}'")
    return None


def _validate_tool_args(
    session: RouterSession,
    tool_call_id: str,
    tool_name: str,
    raw_args: dict[str, Any],
    schema: type[BaseModel],
) -> BaseModel | None:
    """Validate raw tool args against a Pydantic schema.

    On failure, append a tool error message so the agent can retry with
    corrected args, and return ``None``. On success, return the validated
    Pydantic instance.
    """
    try:
        return schema.model_validate(raw_args)
    except ValidationError as exc:
        logger.warning("router invalid {} args: {}", tool_name, exc.error_count())
        _append_tool_result(
            session,
            tool_call_id,
            f"Invalid {tool_name} arguments: {exc}",
        )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    f"The previous {tool_name} call failed validation. "
                    f"Re-issue {tool_name} with corrected arguments."
                ),
            }
        )
        return None


def _handle_ask_user(
    session: RouterSession,
    client: LLMClient,
    tool_call_id: str,
    args: dict[str, Any],
) -> RouterStep | None:
    if session.question_count >= session.max_questions:
        logger.warning("router question limit reached")
        evidence = extract_revenue_evidence(session, client)
        if not evidence.monetization_known:
            return _handle_submit_unresolved(
                session,
                {
                    "resolution": RouterResolution.INSUFFICIENT_INFORMATION.value,
                    "missing_fields": ["monetization"],
                    "reasoning": "Revenue mechanics are still missing after the question limit.",
                },
            )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "Question limit reached. Submit a concrete final answer if resolved, "
                    "or submit_unresolved_answer if the revenue scheme is still unclear."
                ),
            }
        )
        return None

    question_text = args["question"]
    question_kind = QuestionKind(args.get("question_kind") or QuestionKind.PRODUCT_CONTEXT.value)
    option_labels = args.get("options") or _default_options_for_question_kind(question_kind)
    reason = args.get("reason")
    if not _check_question_is_classification(question_text, client):
        logger.warning("router rejected non-classification ask_user question")
        _append_tool_result(
            session,
            tool_call_id,
            "Rejected: this question does not help distinguish between revenue profiles. "
            "Ask about revenue mechanics, product category, or customer segment.",
        )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "Your question was rejected because it does not serve classification. "
                    "Every question must help distinguish between at least two revenue profiles."
                ),
            }
        )
        return None

    question = RouterQuestion(
        text=question_text,
        options=[
            AnswerOption(id=f"opt_{index + 1}", label=label)
            for index, label in enumerate(option_labels)
        ],
        allow_free_text=True,
        reason=reason,
        question_kind=question_kind,
    )
    session.pending_question = question
    session.pending_tool_call_id = tool_call_id
    session.question_count += 1

    session.dialogue.append(
        DialogueTurn(
            role="router",
            content=question.text,
            options=question.options,
            reason=question.reason,
            question_kind=question.question_kind,
        )
    )
    logger.info(
        "router asked question",
        question_kind=question.question_kind.value if question.question_kind else "",
        option_count=len(question.options),
        allow_free_text=question.allow_free_text,
    )
    return RouterStep(status=RouterStepStatus.QUESTION, session=session, question=question)


def _handle_ask_open(
    session: RouterSession,
    client: LLMClient,
    tool_call_id: str,
    args: dict[str, Any],
) -> RouterStep | None:
    if session.question_count >= session.max_questions:
        logger.warning("router question limit reached")
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "Question limit reached. Submit a concrete final answer if resolved, "
                    "or submit_unresolved_answer if the revenue scheme is still unclear."
                ),
            }
        )
        return None

    question_text = args["question"]
    reason = args.get("reason")
    if not _check_question_is_classification(question_text, client):
        logger.warning("router rejected non-classification ask_open question")
        _append_tool_result(
            session,
            tool_call_id,
            "Rejected: this question does not help distinguish between revenue profiles. "
            "Ask about revenue mechanics, product category, or customer segment.",
        )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "Your question was rejected because it does not serve classification. "
                    "Every question must help distinguish between at least two revenue profiles."
                ),
            }
        )
        return None

    question_kind = QuestionKind(args.get("question_kind") or QuestionKind.PRODUCT_CONTEXT.value)
    question = RouterQuestion(
        text=question_text,
        options=[],
        allow_free_text=True,
        reason=reason,
        question_kind=question_kind,
    )
    session.pending_question = question
    session.pending_tool_call_id = tool_call_id
    session.question_count += 1

    session.dialogue.append(
        DialogueTurn(
            role="router",
            content=question.text,
            options=None,
            reason=question.reason,
            question_kind=question.question_kind,
        )
    )
    logger.info(
        "router asked open question",
        question_kind=question.question_kind.value if question.question_kind else "",
        allow_free_text=question.allow_free_text,
    )
    return RouterStep(status=RouterStepStatus.QUESTION, session=session, question=question)


def _block_classify_without_revenue_evidence(
    session: RouterSession,
    client: LLMClient,
    tool_call_id: str,
) -> bool:
    evidence = extract_revenue_evidence(session, client)
    if evidence.user_says_no_monetization:
        _append_tool_result(
            session,
            tool_call_id,
            json.dumps(
                {
                    "status": "blocked",
                    "reason": "no_monetization",
                    "next_action": "submit_unresolved_answer",
                    "resolution": RouterResolution.OUT_OF_TAXONOMY.value,
                    "missing_fields": [],
                },
                ensure_ascii=False,
            ),
        )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "The user says there is no monetization or this is an "
                    "internal/no-revenue tool. Do not classify. Call "
                    "submit_unresolved_answer with resolution='out_of_taxonomy'."
                ),
            }
        )
        return True

    if evidence.user_says_monetization_unknown:
        _append_tool_result(
            session,
            tool_call_id,
            json.dumps(
                {
                    "status": "blocked",
                    "reason": "monetization_not_defined",
                    "next_action": "submit_unresolved_answer",
                    "resolution": RouterResolution.MONETIZATION_NOT_DEFINED.value,
                    "missing_fields": ["monetization"],
                },
                ensure_ascii=False,
            ),
        )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "The user says monetization is not defined. Do not classify. "
                    "Call submit_unresolved_answer with "
                    "resolution='monetization_not_defined' and "
                    "missing_fields=['monetization']."
                ),
            }
        )
        return True

    if not evidence.monetization_known:
        _append_tool_result(
            session,
            tool_call_id,
            json.dumps(
                {
                    "status": "blocked",
                    "reason": "monetization_missing",
                    "next_action": "ask_user",
                    "question_kind": QuestionKind.MONETIZATION.value,
                    "missing_fields": ["monetization"],
                },
                ensure_ascii=False,
            ),
        )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "Revenue mechanics are missing. Ask exactly one monetization "
                    "question using ask_user with question_kind='monetization'. "
                    "Do not call classify or submit_final_answer yet."
                ),
            }
        )
        return True

    return False


def _block_submit_final_without_revenue_evidence(
    session: RouterSession,
    client: LLMClient,
    tool_call_id: str,
) -> bool:
    evidence = extract_revenue_evidence(session, client)
    if evidence.user_says_no_monetization:
        _append_tool_result(
            session,
            tool_call_id,
            "Protocol error: the user says there is no monetization. Use "
            "submit_unresolved_answer with resolution='out_of_taxonomy'.",
        )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "The user says there is no monetization or this is an "
                    "internal/no-revenue tool. Do not submit a resolved concrete "
                    "profile. Call submit_unresolved_answer with "
                    "resolution='out_of_taxonomy'."
                ),
            }
        )
        return True

    if evidence.user_says_monetization_unknown:
        _append_tool_result(
            session,
            tool_call_id,
            "Protocol error: monetization is not defined. Use "
            "submit_unresolved_answer with resolution='monetization_not_defined'.",
        )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "The user says monetization is not defined. Do not submit a "
                    "resolved concrete profile. Call submit_unresolved_answer with "
                    "resolution='monetization_not_defined' and "
                    "missing_fields=['monetization']."
                ),
            }
        )
        return True

    if not evidence.monetization_known:
        _append_tool_result(
            session,
            tool_call_id,
            (
                "Protocol error: revenue mechanics are missing. Ask a monetization "
                "question before submitting a resolved answer."
            ),
        )
        session.messages.append(
            {
                "role": "system",
                "content": (
                    "You cannot submit a resolved concrete profile without explicit "
                    "monetization evidence. Ask_user with "
                    "question_kind='monetization', or use submit_unresolved_answer "
                    "if the user says monetization is unknown/not defined."
                ),
            }
        )
        return True

    return False


def _default_options_for_question_kind(question_kind: QuestionKind) -> list[str]:
    if question_kind == QuestionKind.MONETIZATION:
        return [
            "Customers pay a recurring subscription",
            "Customers pay once for setup or development",
            "Customers pay based on usage volume",
            "Revenue comes from ads or sponsorships",
            "There is no monetization yet",
            "The monetization model is not decided yet",
        ]
    if question_kind == QuestionKind.FINISH_OR_CONTINUE:
        return [
            "Ask one more clarification",
            "Finish as monetization not decided",
        ]
    if question_kind == QuestionKind.CUSTOMER_CONTEXT:
        return ["Consumers", "Businesses", "Both"]
    if question_kind == QuestionKind.MIXED_MODEL:
        return ["One main model", "Multiple revenue streams", "Not sure yet"]
    return ["Product details", "Customer details", "Revenue details", "Not sure yet"]


def _classification_result_from_agent_args(
    session: RouterSession,
    args: dict[str, Any],
) -> dict[str, Any]:
    profile_names = list(session.label_to_profile.values())
    score_map: dict[str, float] = {profile_name: 0.0 for profile_name in profile_names}

    for item in args.get("profile_scores") or []:
        if not isinstance(item, dict):
            continue
        profile_name = item.get("profile_name")
        if profile_name not in score_map:
            continue
        try:
            score = float(item.get("score", 0))
        except (TypeError, ValueError):
            score = 0.0
        score_map[profile_name] = max(score, 0.0)

    distribution = probs_to_percent_distribution(score_map, profile_names)
    threshold = HIGH_CONFIDENCE_THRESHOLD_PCT

    return {
        "distribution": distribution,
        "reasoning": args.get("reasoning") or route_reasoning(distribution, threshold),
        "evidence": {"agent_scores": score_map},
        "threshold": threshold,
    }


def _final_profiles_from_distribution(
    distribution: dict[str, int],
    *,
    threshold: int,
    max_profiles: int = MAX_SELECTED_PROFILES,
    min_margin: int = 15,
    soft_single_threshold: int = 65,
) -> list[str]:
    ranked = sorted(distribution.items(), key=lambda item: -item[1])
    if not ranked:
        return []

    top_name, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0
    margin = top_score - second_score
    if top_score >= threshold or (top_score >= soft_single_threshold and margin >= min_margin):
        return [top_name]
    return [name for name, _ in ranked[:max_profiles]]


def _confidence_from_distribution(
    distribution: dict[str, int],
    profiles: list[str],
) -> int | None:
    if not profiles:
        return None
    if len(profiles) == 1:
        return distribution.get(profiles[0])
    return min(sum(distribution.get(profile, 0) for profile in profiles), 100)


def _handle_submit_final(
    session: RouterSession,
    client: LLMClient,
    args: dict[str, Any],
) -> RouterStep:
    distribution = session.last_distribution or {}
    threshold = HIGH_CONFIDENCE_THRESHOLD_PCT
    profiles = _final_profiles_from_distribution(distribution, threshold=threshold)
    confidence = _confidence_from_distribution(distribution, profiles)
    legacy_profiles = args.get("profiles")
    if legacy_profiles is not None and list(legacy_profiles) != profiles:
        logger.warning(
            "router ignored legacy submit_final_answer profiles: provided={} computed={}",
            legacy_profiles,
            profiles,
        )

    if not profiles:
        evidence = extract_revenue_evidence(session, client)
        missing_fields = ["monetization"] if not evidence.monetization_known else []
        result = RouterResult(
            selected_profiles=[],
            all_profile_probabilities=distribution,
            agent_confidence=None,
            dialogue=session.dialogue,
            reasoning=(
                "Cannot submit a resolved profile because no classifier distribution is available."
            ),
            resolution=RouterResolution.INSUFFICIENT_INFORMATION,
            missing_fields=missing_fields,
        )
    else:
        result = RouterResult(
            selected_profiles=[
                ProfileMatch(
                    profile_name=profile,
                    probability=distribution.get(profile, 0),
                )
                for profile in profiles
            ],
            all_profile_probabilities=distribution,
            agent_confidence=confidence,
            dialogue=session.dialogue,
            reasoning=args["reasoning"],
            resolution=RouterResolution.RESOLVED,
            missing_fields=[],
        )
    logger.info("router final profiles: {}", [p.model_dump() for p in result.selected_profiles])
    return RouterStep(status=RouterStepStatus.COMPLETE, session=session, result=result)


def _handle_submit_unresolved(session: RouterSession, args: dict[str, Any]) -> RouterStep:
    result = RouterResult(
        selected_profiles=[],
        all_profile_probabilities=session.last_distribution or {},
        agent_confidence=None,
        dialogue=session.dialogue,
        reasoning=args["reasoning"],
        resolution=RouterResolution(args["resolution"]),
        missing_fields=args.get("missing_fields", []),
        error=None,
    )
    logger.info("router unresolved resolution: {}", result.resolution.value)
    return RouterStep(status=RouterStepStatus.COMPLETE, session=session, result=result)


def _record_user_answer(
    session: RouterSession,
    user_answer: UserAnswer | str,
) -> RouterStep | None:
    if isinstance(user_answer, str):
        answer = UserAnswer(kind=AnswerKind.TEXT, text=user_answer)
    else:
        answer = UserAnswer.model_validate(user_answer)

    question = session.pending_question
    tool_call_id = session.pending_tool_call_id
    if question is None or tool_call_id is None:
        return _error_step(session, "No pending router question to answer.")

    selected_option_id = None
    if answer.kind == AnswerKind.OPTION:
        option_by_id = {option.id: option for option in question.options}
        selected = option_by_id.get(answer.option_id or "")
        if selected is None:
            return _error_step(session, f"Unknown answer option: {answer.option_id}")
        answer_text = selected.label
        selected_option_id = selected.id
    else:
        if not question.allow_free_text:
            return _error_step(session, "Free-text answer is not allowed for this question.")
        answer_text = answer.text or ""

    session.dialogue.append(
        DialogueTurn(
            role="user",
            content=answer_text,
            selected_option_id=selected_option_id,
        )
    )
    session.messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": answer_text,
        }
    )
    logger.info(
        "router user answer recorded",
        answer_kind=answer.kind.value,
        selected_option_id=selected_option_id or "",
        has_text=bool(answer.text),
    )
    session.pending_question = None
    session.pending_tool_call_id = None
    session.needs_classification = True
    return None


def _fallback_final(session: RouterSession, reasoning: str) -> RouterResult:
    distribution = session.last_distribution or {}
    profiles = _profiles_from_distribution(
        distribution,
        threshold=HIGH_CONFIDENCE_THRESHOLD_PCT,
    )
    if not profiles:
        return RouterResult(
            dialogue=session.dialogue,
            reasoning=reasoning,
            error="Router stopped before any concrete classification was available.",
        )
    return RouterResult(
        selected_profiles=[
            ProfileMatch(profile_name=profile, probability=distribution.get(profile, 0))
            for profile in profiles
        ],
        all_profile_probabilities=distribution,
        dialogue=session.dialogue,
        reasoning=reasoning,
    )


def _profiles_from_distribution(distribution: dict[str, int], threshold: int) -> list[str]:
    ranked = sorted(distribution.items(), key=lambda item: -item[1])
    if not ranked:
        return []
    if ranked[0][1] >= threshold or len(ranked) == 1:
        return [ranked[0][0]]
    return [name for name, _ in ranked[:MAX_SELECTED_PROFILES]]


def _append_tool_result(session: RouterSession, tool_call_id: str, content: str) -> None:
    session.messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": content})


def _error_step(session: RouterSession, error: str) -> RouterStep:
    logger.error("router error: {}", error)
    result = RouterResult(
        selected_profiles=[],
        all_profile_probabilities=session.last_distribution or {},
        dialogue=session.dialogue,
        reasoning=error,
        error=error,
    )
    return RouterStep(status=RouterStepStatus.ERROR, session=session, result=result, error=error)
