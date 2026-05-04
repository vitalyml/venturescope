from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from typing import Any, Literal

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from .config import get_settings
from .prompts import (
    FIELD_DOCS,
    observer_prompt,
    observer_user_answer_prompt,
    planner_prompt,
    reflector_prompt,
)
from .schema import (
    Attempt,
    BusinessIdea,
    BusinessPlan,
    FieldEvidence,
    PlannerDecision,
    SearchResult,
    State,
)
from .search import web_search

log = logging.getLogger(__name__)


# ---------- LLM factory ----------


_PROVIDER_ENV_VARS: dict[str, str] = {
    "mistral_api_key": "MISTRAL_API_KEY",
    "openai_api_key": "OPENAI_API_KEY",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
}


@lru_cache(maxsize=1)
def get_llm() -> ChatLiteLLM:
    settings = get_settings()
    for attr, env_name in _PROVIDER_ENV_VARS.items():
        secret = getattr(settings, attr)
        if secret is not None and env_name not in os.environ:
            os.environ[env_name] = secret.get_secret_value()

    rate_limiter = InMemoryRateLimiter(
        requests_per_second=settings.requests_per_second,
        check_every_n_seconds=0.1,
        max_bucket_size=1,
    )
    return ChatLiteLLM(
        model=settings.model_name,
        temperature=0,
        rate_limiter=rate_limiter,
        max_retries=3,
    )


def _planner_llm() -> Any:
    # function_calling avoids OpenAI's strict json_schema requirement that every
    # property appear in `required`; works across providers (OpenAI, Mistral, Anthropic).
    return get_llm().with_structured_output(PlannerDecision, method="function_calling")


def _evidence_llm() -> Any:
    return get_llm().with_structured_output(FieldEvidence, method="function_calling")


# ---------- Helpers ----------


def _field_sources(plan: BusinessPlan) -> dict[str, str]:
    return {f: BusinessPlan.field_source(f) for f in BusinessPlan.all_fields()}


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


def _currency_mismatch(currency: str, evidence: FieldEvidence) -> bool:
    """Heuristic: flag obvious wrong-currency extractions."""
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


def _capex_sanity(idea: BusinessIdea, field: str, evidence: FieldEvidence) -> bool:
    """Catch order-of-magnitude wrongness for monthly fixed costs vs capex cap."""
    if field != "monthly_fixed_costs" or idea.capex_budget_cap is None:
        return False
    if evidence.value <= 0:
        return False
    return evidence.value > 10 * idea.capex_budget_cap


# ---------- Nodes ----------


def plan_node(state: State) -> dict[str, Any]:
    settings = get_settings()
    iters = state["iterations"] + 1

    if iters > settings.max_iters:
        log.info("max_iters reached → finishing")
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Iteration cap {settings.max_iters} reached.",
        )
        return {"decision": decision, "iterations": iters, "status": "running"}

    plan = state["plan"]
    auto_finish_ok = True
    for f in BusinessPlan.all_fields():
        src = BusinessPlan.field_source(f)
        if src in ("web", "either") and getattr(plan, f) is None:
            auto_finish_ok = False
            break
        if src == "user" and not state["attempts"].get(f):
            auto_finish_ok = False
            break

    if auto_finish_ok and not plan.missing():
        decision = PlannerDecision(
            action="finish",
            reasoning="All raw inputs collected.",
        )
        return {"decision": decision, "iterations": iters, "status": "running"}

    prompt = planner_prompt(
        idea=state["idea"],
        plan=plan,
        attempts=state["attempts"],
        notes=state["notes"],
        iterations=iters,
        max_iters=settings.max_iters,
        field_sources=_field_sources(plan),
    )

    try:
        decision = _planner_llm().invoke(prompt)
    except (ValidationError, ValueError) as e:
        log.warning("planner structured-output failure: %s — finishing", e)
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Planner output invalid: {e}",
        )

    # Per-field cap: force escalation after max_attempts_per_field tries OR if the
    # planner is about to re-issue an identical query (smaller models tend to loop).
    if decision.action == "search" and decision.target_field:
        same = [a for a in _attempts_for(state, decision.target_field) if a.action == "search"]
        prior_queries = {a.query_or_question for a in same if a.query_or_question}
        duplicate = decision.search_query in prior_queries
        if len(same) >= settings.max_attempts_per_field or duplicate:
            reason = "duplicate query" if duplicate else f"cap {settings.max_attempts_per_field}"
            log.info(
                "field %s search loop (%s, attempts=%d) → forcing ask_user",
                decision.target_field,
                reason,
                len(same),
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

    log.info("[%d] plan → %s | %s", iters, decision.action, decision.reasoning)
    return {"decision": decision, "iterations": iters, "status": "running"}


def search_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    assert decision and decision.search_query
    result = web_search(
        decision.search_query,
        location=state["idea"].location,
    )
    log.info("search → %d hits for %r", len(result.hits), decision.search_query)
    return {"last_observation": result}


def observe_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    obs = state["last_observation"]
    assert decision and decision.target_field and obs is not None
    target = decision.target_field
    field_doc = FIELD_DOCS.get(target, target)

    prompt = observer_prompt(
        idea=state["idea"],
        target_field=target,
        field_doc=field_doc,
        search_result=obs,
    )

    try:
        evidence: FieldEvidence = _evidence_llm().invoke(prompt)
    except (ValidationError, ValueError) as e:
        log.warning("observer parse failure: %s", e)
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

    return _merge_evidence(
        state, target, evidence, source_action="search", query_or_question=decision.search_query
    )


def observe_user_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    answer = state["last_user_answer"]
    assert decision and decision.target_field and answer is not None
    target = decision.target_field
    field_doc = FIELD_DOCS.get(target, target)

    prompt = observer_user_answer_prompt(
        idea=state["idea"],
        target_field=target,
        field_doc=field_doc,
        user_answer=answer,
    )

    try:
        evidence: FieldEvidence = _evidence_llm().invoke(prompt)
    except (ValidationError, ValueError) as e:
        log.warning("user-answer parser failure: %s", e)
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

    return _merge_evidence(
        state,
        target,
        evidence,
        source_action="ask_user",
        query_or_question=decision.user_question,
        clear_user_answer=True,
    )


def _merge_evidence(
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
    plan = state["plan"]
    out: dict[str, Any] = {"attempts": attempts}

    if clear_user_answer:
        out["last_user_answer"] = None
    else:
        out["last_observation"] = None

    # Validation gate
    rejected_reason: str | None = None
    if evidence.confidence == "low" or evidence.value == 0:
        rejected_reason = "low confidence or zero value"
    elif _currency_mismatch(idea.currency, evidence):
        rejected_reason = f"currency mismatch (expected {idea.currency})"
    elif _capex_sanity(idea, target, evidence):
        rejected_reason = "monthly_fixed_costs implausibly large vs capex cap"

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
        log.info("validate ✗ %s rejected: %s", target, rejected_reason)
        return out

    new_plan = plan.model_copy(update={target: evidence})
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
    log.info(
        "validate ✓ %s = %s %s (conf=%s, src=%s)",
        target,
        evidence.value,
        evidence.unit or "",
        evidence.confidence,
        evidence.source_url or "user",
    )
    out["plan"] = new_plan
    return out


def reflect_node(state: State) -> dict[str, Any]:
    settings = get_settings()
    prompt = reflector_prompt(
        idea=state["idea"],
        plan=state["plan"],
        attempts=state["attempts"],
        iterations=state["iterations"],
        max_iters=settings.max_iters,
    )
    msg = get_llm().invoke(prompt)
    text = getattr(msg, "content", str(msg)).strip()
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
    log.info("reflect → %s", text[:120])
    return {"notes": notes, "attempts": attempts}


def ask_user_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    assert decision and decision.user_question and decision.target_field
    payload = {
        "field": decision.target_field,
        "question": decision.user_question,
        "reasoning": decision.reasoning,
    }
    answer = interrupt(payload)
    return {"last_user_answer": str(answer)}


def finish_node(state: State) -> dict[str, Any]:
    settings = get_settings()
    if state["iterations"] >= settings.max_iters and state["plan"].missing():
        return {"status": "aborted"}
    return {"status": "done"}


# ---------- Routing ----------


def route_after_plan(state: State) -> str:
    decision = state["decision"]
    assert decision is not None
    return decision.action  # "search" | "reflect" | "ask_user" | "finish"


# ---------- Graph factory ----------


def build_graph() -> StateGraph:
    builder = StateGraph(State)
    builder.add_node("plan", plan_node)
    builder.add_node("search", search_node)
    builder.add_node("observe", observe_node)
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
            "finish": "finish",
        },
    )
    builder.add_edge("search", "observe")
    builder.add_edge("observe", "plan")
    builder.add_edge("ask_user", "observe_user")
    builder.add_edge("observe_user", "plan")
    builder.add_edge("reflect", "plan")
    builder.add_edge("finish", END)
    return builder


def compile_graph() -> Any:
    settings = get_settings()
    if settings.checkpointer == "memory":
        checkpointer: Any = MemorySaver()
    else:
        # SqliteSaver / Postgres etc. can be wired in here later.
        raise NotImplementedError(f"Checkpointer {settings.checkpointer!r} not wired up")
    return build_graph().compile(checkpointer=checkpointer)


def initial_state(idea: BusinessIdea) -> State:
    return State(
        idea=idea,
        plan=BusinessPlan(),
        decision=None,
        last_observation=None,
        last_user_answer=None,
        notes=[],
        attempts={},
        iterations=0,
        status="running",
    )


__all__ = [
    "build_graph",
    "compile_graph",
    "initial_state",
    "Command",
    "SearchResult",
]
