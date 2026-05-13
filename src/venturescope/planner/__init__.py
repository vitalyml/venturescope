from __future__ import annotations

import contextvars
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langgraph.types import Command

from .agent import build_planner_graph, compile_graph, initial_state, planner_event_emitter
from .schema import (
    Attempt,
    BusinessIdea,
    FieldEvidence,
    PlannerDecision,
    PlannerState,
    SearchResult,
    State,
)


def planner_thread_id(conversation_id: UUID) -> str:
    """Namespaced LangGraph thread id for the planner subgraph."""
    return f"{conversation_id}:planner"


@dataclass(frozen=True)
class SearchFinding:
    """One past search the planner ran for the field it is now asking about."""

    query: str
    outcome: str
    source_urls: list[str] = field(default_factory=list)
    note: str | None = None


@dataclass(frozen=True)
class PlannerStepResult:
    """Result of one outer-turn planner invocation."""

    new_schema: dict[str, Any]
    question_text: str | None = None
    suggested_answers: list[str] = field(default_factory=list)
    target_field: str | None = None
    finalized: bool = False
    aborted: bool = False
    soft_extraction_retry: bool = False
    dynamic_decompositions: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    recent_search_findings: list[SearchFinding] = field(default_factory=list)
    # All search attempts produced during THIS outer-turn planner invocation
    # (not filtered to the asked field). Used by the UI to surface what the
    # agent actually did during the step.
    turn_searches: list[SearchFinding] = field(default_factory=list)


def _extract_interrupt_payload(result: Mapping[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0] if isinstance(interrupts, list | tuple) else interrupts
    value = getattr(first, "value", None)
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(first, Mapping):
        return dict(first)
    return None


def _last_attempt_outcome(
    attempts: Mapping[str, Any] | None, target_field: str | None
) -> str | None:
    if not attempts or not target_field:
        return None
    bucket = attempts.get(target_field)
    if not bucket:
        prefix = f"{target_field}#"
        component_keys = sorted(
            key for key in attempts if isinstance(key, str) and key.startswith(prefix)
        )
        if component_keys:
            bucket = attempts.get(component_keys[-1])
    if not bucket:
        return None
    last = bucket[-1]
    outcome = getattr(last, "outcome", None)
    if outcome is None and isinstance(last, Mapping):
        outcome = last.get("outcome")
    if outcome is None:
        return None
    return str(outcome)


def run_planner_step(
    graph: Any,
    *,
    conversation_id: UUID,
    idea: BusinessIdea | None,
    profile: Mapping[str, Any] | None,
    prior_schema: dict[str, Any] | None,
    user_message: str | None,
    previous_target_field: str | None,
    prior_dynamic_decompositions: Mapping[str, list[dict[str, Any]]] | None = None,
    on_event: Callable[[str], None] | None = None,
) -> PlannerStepResult:
    """Drive one outer-turn step of the planner subgraph.

    First call after profile detection: pass ``idea`` and ``profile``; optional
    ``prior_schema`` is used as the bootstrap BusinessDocument. Subsequent calls pass
    ``user_message`` (the user's reply to the prior ask_user interrupt) and
    leave ``idea``/``profile`` as ``None``.

    ``prior_dynamic_decompositions`` carries decompositions across an abort+rebootstrap
    so the user's component-level progress is not erased.
    """
    config: dict[str, Any] = {"configurable": {"thread_id": planner_thread_id(conversation_id)}}

    # Capture the planner's iteration counter before invoking so we can later
    # identify which search attempts belong to THIS outer-turn step.
    pre_snapshot = graph.get_state(config)
    pre_iteration = (
        int(pre_snapshot.values.get("iterations", 0))
        if pre_snapshot is not None and pre_snapshot.values
        else 0
    )

    # Bind the live-progress emitter for the duration of this invocation so
    # nested planner nodes (search/observe/plan/calculate) can push messages
    # back to the surrounding UI. When ``on_event`` is None the caller may
    # have already installed an emitter higher up the stack (e.g. the outer
    # ``run_turn`` does this for the whole conversation turn) — do NOT reset
    # the context var in that case or we silently swallow every planner event.
    token: contextvars.Token[Callable[[str], None] | None] | None = (
        planner_event_emitter.set(on_event) if on_event is not None else None
    )
    try:
        if idea is not None:
            bootstrap_state = initial_state(
                idea,
                profile,
                prior_schema=prior_schema,
                prior_dynamic_decompositions=prior_dynamic_decompositions,
            )
            result = graph.invoke(bootstrap_state, config=config)
        elif user_message is not None:
            result = graph.invoke(Command(resume=user_message), config=config)
        else:
            snapshot = graph.get_state(config)
            result = dict(snapshot.values) if snapshot is not None else {}
    finally:
        if token is not None:
            planner_event_emitter.reset(token)

    if not isinstance(result, dict):
        result = dict(result)

    interrupt_payload = _extract_interrupt_payload(result)
    snapshot = graph.get_state(config)
    snapshot_values: Mapping[str, Any] = (
        snapshot.values if snapshot is not None and snapshot.values else {}
    )

    new_schema: dict[str, Any] = result.get("schema") or snapshot_values.get("schema") or {}
    attempts = result.get("attempts") or snapshot_values.get("attempts") or {}
    status = result.get("status") or snapshot_values.get("status") or "running"
    dynamic_decompositions: dict[str, list[dict[str, Any]]] = dict(
        result.get("dynamic_decompositions") or snapshot_values.get("dynamic_decompositions") or {}
    )

    question_text: str | None = None
    suggested_answers: list[str] = []
    target_field: str | None = None
    finalized = False
    aborted = False

    target_component: str | None = None
    if interrupt_payload is not None:
        question_text = interrupt_payload.get("question")
        target_field = interrupt_payload.get("field")
        target_component = interrupt_payload.get("component")
        raw_suggestions = interrupt_payload.get("suggested_answers") or []
        suggested_answers = [str(s) for s in raw_suggestions]
    else:
        if status == "done":
            finalized = True
        elif status == "aborted":
            aborted = True

    soft_extraction_retry = False
    if (
        target_field is not None
        and previous_target_field is not None
        and target_field == previous_target_field
    ):
        # For composite fields (components), check only the specific component being asked —
        # not the alphabetically last one — to avoid false retries when moving between components.
        specific_key = f"{target_field}#{target_component}" if target_component else target_field
        bucket = attempts.get(specific_key) if attempts else None
        if bucket:
            last = bucket[-1]
            last_outcome = getattr(last, "outcome", None)
            if last_outcome is None and isinstance(last, Mapping):
                last_outcome = last.get("outcome")
            if last_outcome in {"low_confidence", "no_data"}:
                soft_extraction_retry = True

    recent_search_findings = (
        _recent_search_findings(attempts, target_field, target_component)
        if target_field is not None
        else []
    )
    turn_searches = _turn_searches(attempts, iteration_floor=pre_iteration)

    return PlannerStepResult(
        new_schema=new_schema,
        question_text=question_text,
        suggested_answers=suggested_answers,
        target_field=target_field,
        finalized=finalized,
        aborted=aborted,
        soft_extraction_retry=soft_extraction_retry,
        dynamic_decompositions=dynamic_decompositions,
        recent_search_findings=recent_search_findings,
        turn_searches=turn_searches,
    )


def _turn_searches(
    attempts: Mapping[str, Any] | None,
    *,
    iteration_floor: int,
) -> list[SearchFinding]:
    """All search attempts produced in the current outer-turn planner step.

    Walks every bucket in ``attempts``, filters to action="search" with
    ``iteration > iteration_floor`` (i.e. recorded during this invocation),
    and returns them ordered chronologically.
    """
    if not attempts:
        return []
    items: list[tuple[int, SearchFinding]] = []
    for bucket in attempts.values():
        if not bucket:
            continue
        for raw in bucket:
            action = (
                getattr(raw, "action", None) if not isinstance(raw, Mapping) else raw.get("action")
            )
            if action != "search":
                continue
            iteration = (
                getattr(raw, "iteration", 0)
                if not isinstance(raw, Mapping)
                else raw.get("iteration", 0)
            )
            try:
                iter_int = int(iteration or 0)
            except (TypeError, ValueError):
                iter_int = 0
            if iter_int <= iteration_floor:
                continue
            query = (
                getattr(raw, "query_or_question", None)
                if not isinstance(raw, Mapping)
                else raw.get("query_or_question")
            )
            if not query:
                continue
            outcome = (
                getattr(raw, "outcome", None)
                if not isinstance(raw, Mapping)
                else raw.get("outcome")
            )
            urls_raw = (
                getattr(raw, "source_urls", None)
                if not isinstance(raw, Mapping)
                else raw.get("source_urls")
            )
            note = getattr(raw, "note", None) if not isinstance(raw, Mapping) else raw.get("note")
            items.append(
                (
                    iter_int,
                    SearchFinding(
                        query=str(query),
                        outcome=str(outcome) if outcome else "unknown",
                        source_urls=[str(u) for u in (urls_raw or []) if u],
                        note=str(note) if note else None,
                    ),
                )
            )
    items.sort(key=lambda kv: kv[0])
    return [finding for _, finding in items]


def _recent_search_findings(
    attempts: Mapping[str, Any] | None,
    target_field: str,
    target_component: str | None,
    *,
    max_findings: int = 4,
) -> list[SearchFinding]:
    if not attempts:
        return []
    keys: list[str] = [target_field]
    if target_component is not None:
        keys.insert(0, f"{target_field}#{target_component}")
    seen_queries: set[str] = set()
    findings: list[SearchFinding] = []
    for key in keys:
        bucket = attempts.get(key)
        if not bucket:
            continue
        for raw in reversed(bucket):
            action = (
                getattr(raw, "action", None) if not isinstance(raw, Mapping) else raw.get("action")
            )
            if action != "search":
                continue
            query = (
                getattr(raw, "query_or_question", None)
                if not isinstance(raw, Mapping)
                else raw.get("query_or_question")
            )
            if not query or query in seen_queries:
                continue
            outcome = (
                getattr(raw, "outcome", None)
                if not isinstance(raw, Mapping)
                else raw.get("outcome")
            )
            urls_raw = (
                getattr(raw, "source_urls", None)
                if not isinstance(raw, Mapping)
                else raw.get("source_urls")
            )
            note = getattr(raw, "note", None) if not isinstance(raw, Mapping) else raw.get("note")
            seen_queries.add(query)
            findings.append(
                SearchFinding(
                    query=str(query),
                    outcome=str(outcome) if outcome else "unknown",
                    source_urls=[str(u) for u in (urls_raw or []) if u],
                    note=str(note) if note else None,
                )
            )
            if len(findings) >= max_findings:
                return findings
    return findings


__all__ = [
    "build_planner_graph",
    "compile_graph",
    "initial_state",
    "planner_thread_id",
    "run_planner_step",
    "PlannerStepResult",
    "SearchFinding",
    "BusinessIdea",
    "PlannerDecision",
    "FieldEvidence",
    "Attempt",
    "PlannerState",
    "SearchResult",
    "State",
    "Command",
]
