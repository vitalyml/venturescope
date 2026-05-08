from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from venturescope.calculators import calculate_subscription_recurring
from venturescope.config import get_settings as get_app_settings
from venturescope.contracts import BusinessDocument, CalculatorRunStatus
from venturescope.llm.client import LLMClient
from venturescope.llm.errors import LLMError, LLMInvalidOutputError, LLMTimeoutError
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.openai_client import OpenAIClient
from venturescope.observability.logging import get_logger

from .config import get_planner_settings
from .prompts import (
    field_doc_for,
    observer_prompt,
    observer_user_answer_prompt,
    planner_prompt,
    reflector_prompt,
)
from .schema import (
    Attempt,
    BusinessIdea,
    FieldEvidence,
    PlannerDecision,
    SearchResult,
    State,
)
from .schema_adapter import (
    empty_schema_for_profile,
    field_source,
    iter_schema_leaves,
    merge_evidence,
    missing_leaves,
)

# Structured logs use ``log.bind(**fields).<level>(msg)`` (equivalent to the prior
# stdlib ``log.<level>(msg, extra={...})`` form). Message strings are preserved
# verbatim, including ``%s``-style placeholders, and pre-formatted with ``%`` so
# Loguru's ``str.format`` substitution does not consume them.
log = get_logger(__name__)


_MONETARY_LEAF_PATHS: frozenset[str] = frozenset(
    {
        "core.founding_capital",
        "core.capex_initial",
        "core.opex_salaries_monthly",
        "core.opex_rent_utilities_monthly",
        "customer_dynamics.acquisition_cost_per_customer",
        "revenue_streams[0].price_per_unit",
        "revenue_streams[0].variable_cost_per_unit",
    }
)


@lru_cache(maxsize=1)
def _llm() -> LLMClient:
    app_settings = get_app_settings()
    if app_settings.fake_llm:
        return FakeLLMClient.from_env()
    planner_settings = get_planner_settings()
    return OpenAIClient(
        model=planner_settings.llm_model,
        api_key=app_settings.require_openai_api_key(),
        timeout=planner_settings.llm_timeout_s,
    )


def _field_sources(schema_dict: dict[str, Any]) -> dict[str, str]:
    return {path: field_source(path) for path, _ in iter_schema_leaves(schema_dict)}


def _attempts_for(state: State, field: str | None) -> list[Attempt]:
    if not field:
        return []
    return state["attempts"].get(field, [])


def _record(state_attempts: dict[str, list[Attempt]], field: str | None, attempt: Attempt) -> None:
    key = field or "_global"
    state_attempts.setdefault(key, []).append(attempt)


_CURRENCY_SYMBOLS = {
    "RUB": ["₽", "руб", "rub"],
    "USD": ["$", "usd"],
    "EUR": ["€", "eur"],
    "GBP": ["£", "gbp"],
    "KZT": ["₸", "kzt", "тенге"],
    "UAH": ["₴", "uah", "грн"],
    "PLN": ["zł", "pln"],
}


def _currency_mismatch(currency: str, field: str, evidence: FieldEvidence) -> bool:
    if field not in _MONETARY_LEAF_PATHS:
        return False
    haystack = " ".join(
        filter(None, [evidence.unit or "", evidence.note or "", evidence.source_url or ""])
    ).lower()
    if not haystack:
        return False
    expected_markers = _CURRENCY_SYMBOLS.get(currency.upper(), [currency.lower()])
    has_expected = any(m.lower() in haystack for m in expected_markers)
    foreign_markers: list[str] = []
    for code, markers in _CURRENCY_SYMBOLS.items():
        if code == currency.upper():
            continue
        foreign_markers.extend(m.lower() for m in markers)
    has_foreign = any(re.search(rf"(?<![a-z]){re.escape(m)}", haystack) for m in foreign_markers)
    if has_expected:
        return False
    return has_foreign


def _capex_value(schema_dict: dict[str, Any]) -> float | None:
    core = schema_dict.get("core") if isinstance(schema_dict, dict) else None
    if not isinstance(core, dict):
        return None
    capex = core.get("capex_initial")
    if isinstance(capex, dict):
        value = capex.get("value")
        if isinstance(value, int | float):
            return float(value)
    return None


def _capex_sanity(
    idea: BusinessIdea, schema_dict: dict[str, Any], field: str, evidence: FieldEvidence
) -> bool:
    if field != "core.opex_rent_utilities_monthly":
        return False
    if not isinstance(evidence.value, int | float):
        return False
    if evidence.value <= 0:
        return False
    capex = _capex_value(schema_dict)
    if capex is None:
        capex = idea.capex_budget_cap
    if capex is None or capex <= 0:
        return False
    return evidence.value > 10 * capex


def _profile_has_calculator(profile_name: str | None) -> bool:
    return profile_name == "subscription_recurring"


def _subscription_calculation_status(schema_dict: dict[str, Any]) -> tuple[str | None, bool]:
    computed = schema_dict.get("computed") if isinstance(schema_dict, dict) else None
    if not isinstance(computed, Mapping):
        return None, False
    subscription = computed.get("subscription_recurring")
    if not isinstance(subscription, Mapping):
        return None, False
    status = subscription.get("status")
    status_text = str(status) if status is not None else None
    context = subscription.get("calculation_context")
    current = isinstance(context, Mapping) and context.get("input_revision") == schema_dict.get(
        "input_revision"
    )
    return status_text, current


def _successful_calculation_current(state: State) -> bool:
    status, current = _subscription_calculation_status(state["schema"])
    return status == CalculatorRunStatus.SUCCESS.value and current


def _calculation_attempt_limit_reached(state: State) -> bool:
    settings = get_planner_settings()
    return state.get("calculation_attempts", 0) >= settings.max_calculation_attempts


def _blocked_calculation_question(question: str) -> str:
    lowered = question.lower()
    if "tried to run" in lowered or "already attempted" in lowered:
        return question
    return (
        "I tried to run the subscription financial model, but it still needs more "
        f"information. {question}"
    )


def _adjust_calculation_decision(state: State, decision: PlannerDecision) -> PlannerDecision:
    profile_name = state.get("profile_name")
    if not _profile_has_calculator(profile_name):
        return decision

    if (
        state.get("last_calculation_status") == CalculatorRunStatus.BLOCKED.value
        and decision.action == "ask_user"
        and decision.user_question is not None
    ):
        return decision.model_copy(
            update={"user_question": _blocked_calculation_question(decision.user_question)}
        )

    if (
        state.get("last_calculation_status") == CalculatorRunStatus.BLOCKED.value
        and decision.action == "finish"
    ):
        return PlannerDecision(
            action="reflect",
            reasoning="Calculator was blocked; inspect missing inputs before finishing.",
        )

    if decision.action == "finish" and not _successful_calculation_current(state):
        if _calculation_attempt_limit_reached(state):
            return decision
        return PlannerDecision(
            action="calculate",
            reasoning="Run the deterministic calculator before finishing this profile.",
        )

    return decision


def plan_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    iters = state["iterations"] + 1

    if state.get("status") == "aborted":
        decision = PlannerDecision(action="finish", reasoning="Planner already aborted.")
        return {"decision": decision, "iterations": iters, "status": "aborted"}

    if iters > settings.max_iters:
        log.info("max_iters reached → finishing")
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Iteration cap {settings.max_iters} reached.",
        )
        return {"decision": decision, "iterations": iters, "status": "running"}

    schema_dict = state["schema"]
    if (
        _profile_has_calculator(state.get("profile_name"))
        and state.get("calculation_attempts", 0) >= settings.max_calculation_attempts
        and state.get("last_calculation_status") in {CalculatorRunStatus.BLOCKED.value, "ERROR"}
    ):
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Calculation cap {settings.max_calculation_attempts} reached.",
        )
        return {"decision": decision, "iterations": iters, "status": "aborted"}

    if _profile_has_calculator(state.get("profile_name")) and _successful_calculation_current(
        state
    ):
        decision = PlannerDecision(
            action="finish",
            reasoning="Deterministic calculator completed successfully.",
        )
        return {"decision": decision, "iterations": iters, "status": "running"}

    auto_finish_ok = True
    for path, leaf in iter_schema_leaves(schema_dict):
        src = field_source(path)
        leaf_value = leaf.get("value") if isinstance(leaf, dict) else None
        if src in ("web", "either") and leaf_value is None:
            auto_finish_ok = False
            break
        if src == "user" and leaf_value is None and not state["attempts"].get(path):
            auto_finish_ok = False
            break

    missing = missing_leaves(schema_dict)
    if auto_finish_ok and not missing:
        decision = PlannerDecision(
            action="finish",
            reasoning="All raw inputs collected.",
        )
        decision = _adjust_calculation_decision(state, decision)
        return {"decision": decision, "iterations": iters, "status": "running"}

    system, user = planner_prompt(
        idea=state["idea"],
        schema_dict=schema_dict,
        attempts=state["attempts"],
        notes=state["notes"],
        iterations=iters,
        max_iters=settings.max_iters,
        field_sources=_field_sources(schema_dict),
        missing=missing,
        profile_name=state.get("profile_name", ""),
        terminology=state.get("terminology", {}),
        critical_parameters=state.get("critical_parameters", []),
        last_calculation_status=state.get("last_calculation_status"),
        last_calculation_errors=state.get("last_calculation_errors", []),
    )

    try:
        decision = _llm().structured(system, user, schema=PlannerDecision, temperature=0.0)
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"error_class": type(e).__name__}).warning(
            "planner structured-output failure: %s — finishing" % e  # noqa: UP031
        )
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Planner output invalid: {e}",
        )

    if decision.action == "search" and decision.target_field:
        same = [a for a in _attempts_for(state, decision.target_field) if a.action == "search"]
        prior_queries = {a.query_or_question for a in same if a.query_or_question}
        duplicate = decision.search_query in prior_queries
        if len(same) >= settings.max_attempts_per_field or duplicate:
            reason = "duplicate query" if duplicate else f"cap {settings.max_attempts_per_field}"
            log.bind(
                **{
                    "target_field": decision.target_field,
                    "reason": reason,
                    "attempts": len(same),
                }
            ).info(
                "field %s search loop (%s, attempts=%d) → forcing ask_user"  # noqa: UP031
                % (decision.target_field, reason, len(same))
            )
            decision = PlannerDecision(
                action="ask_user",
                target_field=decision.target_field,
                user_question=(
                    f"I couldn't find reliable data for {decision.target_field}. "
                    "Could you provide a value (with units) based on your own assumptions?"
                ),
                reasoning="Per-field search cap reached.",
            )

    if decision.action == "ask_user" and decision.target_field:
        same = [a for a in _attempts_for(state, decision.target_field) if a.action == "ask_user"]
        if len(same) >= settings.max_attempts_per_field:
            log.bind(
                **{
                    "target_field": decision.target_field,
                    "attempts": len(same),
                }
            ).info(
                "field %s ask_user cap reached (attempts=%d) → finishing"  # noqa: UP031
                % (decision.target_field, len(same))
            )
            decision = PlannerDecision(
                action="finish",
                reasoning=(
                    f"Ask-user cap {settings.max_attempts_per_field} reached for "
                    f"{decision.target_field}."
                ),
            )
            decision = _adjust_calculation_decision(state, decision)
            log.bind(
                **{
                    "iteration": iters,
                    "action": decision.action,
                    "reasoning": decision.reasoning,
                }
            ).info("[%d] plan → %s | %s" % (iters, decision.action, decision.reasoning))  # noqa: UP031
            return {"decision": decision, "iterations": iters, "status": "aborted"}

    decision = _adjust_calculation_decision(state, decision)
    log.bind(
        **{
            "iteration": iters,
            "action": decision.action,
            "reasoning": decision.reasoning,
        }
    ).info("[%d] plan → %s | %s" % (iters, decision.action, decision.reasoning))  # noqa: UP031
    return {"decision": decision, "iterations": iters, "status": "running"}


def search_node(state: State) -> dict[str, Any]:
    raise NotImplementedError("planner search not yet wired")


def calculate_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    attempts = state.get("calculation_attempts", 0) + 1
    if attempts > settings.max_calculation_attempts:
        return {
            "calculation_attempts": attempts,
            "last_calculation_status": "ERROR",
            "last_calculation_errors": ["calculator failed: attempt limit reached"],
            "status": "aborted",
        }

    if state.get("profile_name") != "subscription_recurring":
        return {
            "calculation_attempts": attempts,
            "last_calculation_status": "ERROR",
            "last_calculation_errors": [
                f"calculator failed: no calculator for profile {state.get('profile_name')!r}"
            ],
            "status": "aborted",
        }

    app_settings = get_app_settings()
    try:
        calculated = calculate_subscription_recurring(
            BusinessDocument.model_validate(state["schema"]),
            projection_months=app_settings.calculator_projection_months,
            monte_carlo_runs=app_settings.calculator_monte_carlo_runs,
            random_seed=app_settings.calculator_random_seed,
        )
    except Exception as exc:
        error_class = type(exc).__name__
        log.exception("subscription calculator failed: %s", error_class)
        return {
            "calculation_attempts": attempts,
            "last_calculation_status": "ERROR",
            "last_calculation_errors": [f"calculator failed: {error_class}"],
            "status": "aborted",
        }

    computed = calculated.computed.subscription_recurring if calculated.computed else None
    status = computed.status.value if computed is not None else "ERROR"
    errors = list(computed.errors) if computed is not None else ["calculator produced no result"]
    return {
        "schema": calculated.model_dump(mode="json"),
        "calculation_attempts": attempts,
        "last_calculation_status": status,
        "last_calculation_errors": errors,
        "status": "running",
    }


def observe_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    obs = state["last_observation"]
    assert decision and decision.target_field and obs is not None
    target = decision.target_field
    field_doc = field_doc_for(target, state.get("terminology"))

    system, user = observer_prompt(
        idea=state["idea"],
        target_field=target,
        field_doc=field_doc,
        search_result=obs,
    )

    try:
        evidence: FieldEvidence = _llm().structured(
            system, user, schema=FieldEvidence, temperature=0.0
        )
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "observer parse failure: %s" % e  # noqa: UP031
        )
        attempts = dict(state["attempts"])
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action="search",
                target_field=target,
                query_or_question=decision.search_query,
                outcome="no_data",
                note=f"observer parse error: {e}",
            ),
        )
        return {"attempts": attempts, "last_observation": None}

    return _merge_evidence_into_state(
        state, target, evidence, source_action="search", query_or_question=decision.search_query
    )


def observe_user_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    answer = state["last_user_answer"]
    assert decision and decision.target_field and answer is not None
    target = decision.target_field
    field_doc = field_doc_for(target, state.get("terminology"))

    system, user = observer_user_answer_prompt(
        idea=state["idea"],
        target_field=target,
        field_doc=field_doc,
        user_answer=answer,
    )

    try:
        evidence: FieldEvidence = _llm().structured(
            system, user, schema=FieldEvidence, temperature=0.0
        )
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "user-answer parser failure: %s" % e  # noqa: UP031
        )
        attempts = dict(state["attempts"])
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action="ask_user",
                target_field=target,
                query_or_question=decision.user_question,
                outcome="no_data",
                note=f"parse error: {e}",
            ),
        )
        return {"attempts": attempts, "last_user_answer": None}

    return _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="ask_user",
        query_or_question=decision.user_question,
        clear_user_answer=True,
    )


def _merge_evidence_into_state(
    state: State,
    target: str,
    evidence: FieldEvidence,
    *,
    source_action: Literal["search", "ask_user"],
    query_or_question: str | None,
    clear_user_answer: bool = False,
) -> dict[str, Any]:
    idea = state["idea"]
    attempts = dict(state["attempts"])
    schema_dict = state["schema"]
    out: dict[str, Any] = {"attempts": attempts}

    if clear_user_answer:
        out["last_user_answer"] = None
    else:
        out["last_observation"] = None

    rejected_reason: str | None = None
    if evidence.confidence == "low":
        rejected_reason = "low confidence"
    elif _currency_mismatch(idea.currency, target, evidence):
        rejected_reason = f"currency mismatch (expected {idea.currency})"
    elif _capex_sanity(idea, schema_dict, target, evidence):
        rejected_reason = "opex_rent_utilities_monthly implausibly large vs capex_initial"

    if rejected_reason:
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action=source_action,
                target_field=target,
                query_or_question=query_or_question,
                outcome="low_confidence" if evidence.confidence == "low" else "no_data",
                note=rejected_reason,
            ),
        )
        log.bind(**{"target_field": target, "rejected_reason": rejected_reason}).info(
            "validate ✗ %s rejected: %s" % (target, rejected_reason)  # noqa: UP031
        )
        return out

    try:
        new_schema = merge_evidence(
            schema_dict,
            target,
            evidence,
            expected_currency=idea.currency,
        )
    except (KeyError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "merge_evidence failed for %s: %s" % (target, e)  # noqa: UP031
        )
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action=source_action,
                target_field=target,
                query_or_question=query_or_question,
                outcome="no_data",
                note=f"merge error: {e}",
            ),
        )
        return out

    _record(
        attempts,
        target,
        Attempt(
            iteration=state["iterations"],
            action=source_action,
            target_field=target,
            query_or_question=query_or_question,
            outcome="filled",
            note=f"value={evidence.value} {evidence.unit or ''}".strip(),
        ),
    )
    log.bind(
        **{
            "target_field": target,
            "value": evidence.value,
            "unit": evidence.unit or "",
            "confidence": evidence.confidence,
            "source_url": evidence.source_url or "user",
        }
    ).info(
        "validate ✓ %s = %s %s (conf=%s, src=%s)"  # noqa: UP031
        % (
            target,
            evidence.value,
            evidence.unit or "",
            evidence.confidence,
            evidence.source_url or "user",
        )
    )
    out["schema"] = new_schema
    return out


def reflect_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    schema_dict = state["schema"]
    system, user = reflector_prompt(
        idea=state["idea"],
        schema_dict=schema_dict,
        attempts=state["attempts"],
        iterations=state["iterations"],
        max_iters=settings.max_iters,
        missing=missing_leaves(schema_dict),
    )
    try:
        text = _llm().complete(system, user, temperature=0.2).strip()
    except LLMError as e:
        log.bind(**{"error_class": type(e).__name__}).warning(
            "reflector failure: %s" % e  # noqa: UP031
        )
        text = "(reflection skipped due to LLM error)"
    notes = [*state["notes"], text]
    attempts = dict(state["attempts"])
    _record(
        attempts,
        None,
        Attempt(
            iteration=state["iterations"],
            action="reflect",
            target_field=None,
            query_or_question=None,
            outcome="noted",
            note=text[:120],
        ),
    )
    log.bind(**{"reflection": text[:120]}).info("reflect → %s" % text[:120])  # noqa: UP031
    return {"notes": notes, "attempts": attempts}


def ask_user_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    assert decision and decision.user_question and decision.target_field
    payload = {
        "field": decision.target_field,
        "question": decision.user_question,
        "reasoning": decision.reasoning,
        "suggested_answers": list(decision.suggested_answers),
    }
    answer = interrupt(payload)
    return {"last_user_answer": str(answer)}


def finish_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    if state.get("status") == "aborted":
        return {"status": "aborted"}
    if state["iterations"] >= settings.max_iters and missing_leaves(state["schema"]):
        return {"status": "aborted"}
    return {"status": "done"}


def route_after_plan(state: State) -> str:
    decision = state["decision"]
    assert decision is not None
    return decision.action


def _build_state_graph() -> Any:
    builder = StateGraph(State)
    builder.add_node("plan", plan_node)
    builder.add_node("search", search_node)
    builder.add_node("observe", observe_node)
    builder.add_node("calculate", calculate_node)
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("observe_user", observe_user_node)
    builder.add_node("reflect", reflect_node)
    builder.add_node("finish", finish_node)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges(
        "plan",
        route_after_plan,
        {
            "search": "search",
            "reflect": "reflect",
            "ask_user": "ask_user",
            "calculate": "calculate",
            "finish": "finish",
        },
    )
    builder.add_edge("search", "observe")
    builder.add_edge("observe", "plan")
    builder.add_edge("calculate", "plan")
    builder.add_edge("ask_user", "observe_user")
    builder.add_edge("observe_user", "plan")
    builder.add_edge("reflect", "plan")
    builder.add_edge("finish", END)
    return builder


def build_planner_graph(checkpointer: Any) -> Any:
    return _build_state_graph().compile(checkpointer=checkpointer)


def compile_graph() -> Any:
    return build_planner_graph(MemorySaver())


def initial_state(
    idea: BusinessIdea,
    profile: Mapping[str, Any] | None = None,
    prior_schema: Mapping[str, Any] | None = None,
) -> State:
    profile_dict = dict(profile) if profile else {}
    if prior_schema is not None:
        schema_dict = BusinessDocument.model_validate(prior_schema).model_dump(mode="json")
    else:
        schema_dict = empty_schema_for_profile(profile_dict, currency=idea.currency)
    profile_name = str(profile_dict.get("name", "")) if profile_dict else ""
    terminology_raw = profile_dict.get("terminology") if profile_dict else None
    terminology = (
        {str(k): str(v) for k, v in terminology_raw.items()}
        if isinstance(terminology_raw, dict)
        else {}
    )
    critical_raw = profile_dict.get("critical_parameters") if profile_dict else None
    critical_parameters = [str(p) for p in critical_raw] if isinstance(critical_raw, list) else []
    return State(
        idea=idea,
        schema=schema_dict,
        profile_name=profile_name,
        terminology=terminology,
        critical_parameters=critical_parameters,
        decision=None,
        last_observation=None,
        last_user_answer=None,
        notes=[],
        attempts={},
        calculation_attempts=0,
        last_calculation_status=None,
        last_calculation_errors=[],
        iterations=0,
        status="running",
    )


__all__ = [
    "build_planner_graph",
    "compile_graph",
    "initial_state",
    "Command",
    "SearchResult",
]
