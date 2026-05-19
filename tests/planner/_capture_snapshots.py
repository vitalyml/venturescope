"""Capture pre-refactor parity snapshots for the planner subgraph.

This script drives the **real** planner subgraph (``build_planner_graph`` with
an in-memory checkpointer) end-to-end via ``run_planner_step``. For each
scripted scenario it captures:

* The verbatim sequence of ``_emit_event(...)`` payload strings (no emoji
  stripping, no normalization).
* A per-iteration sequence of state deltas (``iterations``, ``status``,
  ``decision`` action/target, ``last_calculation_status``, ``notes`` count).
* The final serialized ``PlannerState`` (``model_dump(mode="json",
  by_alias=True)``) read from the checkpointer after the run finishes.

Fixtures are written deterministically (``sort_keys=True``, ``indent=2``,
``ensure_ascii=False``) to ``tests/planner/fixtures/``.

Run with::

    poetry run python tests/planner/_capture_snapshots.py

The script is intentionally NOT a pytest module — it is a one-shot capture
utility committed alongside the fixtures it produces so later refactor stages
can reproduce or audit the baseline.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver

import venturescope.search as _venturescope_search
from venturescope import config as app_config
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.planner import (
    PlannerStepResult,
    build_planner_graph,
    planner_event_emitter,
    planner_thread_id,
    run_planner_step,
)
from venturescope.planner import agent as planner_agent
from venturescope.planner.config import get_planner_settings
from venturescope.planner.schema import (
    BusinessIdea,
    FieldEvidence,
    PlannerDecision,
    PlannerState,
)
from venturescope.planner.search import NoopSearch
from venturescope.schema.profiles import load_profile
from venturescope.search.schema import SearchTelemetry

FIXTURES_DIR = Path(__file__).parent / "fixtures"

SCENARIOS = ("happy", "max_iters", "llm_failure", "calc_blocked", "search_no_obs")


def _idea() -> BusinessIdea:
    return BusinessIdea(
        description="A subscription SaaS for design agencies",
        location="USA",
        currency="USD",
        target_audience="Small design agencies",
        capex_budget_cap=10_000.0,
        time_horizon_months=12,
        today=date(2026, 5, 4),
    )


def _profile(name: str = "subscription_recurring") -> dict[str, Any]:
    return load_profile(name)


_ORIGINAL_LLM = planner_agent._llm
_ORIGINAL_SEARCH = planner_agent._search
_ORIGINAL_SEARCH_FIELD = _venturescope_search.search_field


def _no_data_search_field(**_kwargs: Any) -> tuple[Any, SearchTelemetry]:
    """Stub for ``search_field`` that mimics NoopSearch — never returns data.

    Used by snapshot capture and unit tests so the planner-graph runs end-to-end
    without touching ADK / OpenAI. ``None`` evidence triggers the search_node
    "technical failure" branch, recording an ``outcome="no_data"`` attempt.
    """
    return (None, SearchTelemetry(finish_reason="upstream_failure", error="stubbed"))


def _install_fake_llm(client: FakeLLMClient) -> None:
    """Force the planner to use ``client`` via lru-cache bypass."""
    app_config.get_settings.cache_clear()
    if hasattr(planner_agent._llm, "cache_clear"):
        planner_agent._llm.cache_clear()
    planner_agent._llm = lambda: client  # type: ignore[assignment]
    # Vestigial: ``_search()`` factory is still called by ``_fetch_u_plus_ref_benchmark``
    # until MR2 Step 2; keep the NoopSearch stub for that path.
    planner_agent._search = lambda: NoopSearch()  # type: ignore[assignment]
    _venturescope_search.search_field = _no_data_search_field  # type: ignore[assignment]


def _reset_caches() -> None:
    planner_agent._llm = _ORIGINAL_LLM  # type: ignore[assignment]
    planner_agent._search = _ORIGINAL_SEARCH  # type: ignore[assignment]
    _venturescope_search.search_field = _ORIGINAL_SEARCH_FIELD  # type: ignore[assignment]
    if hasattr(planner_agent._llm, "cache_clear"):
        planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()
    app_config.get_settings.cache_clear()


def _build_graph() -> Any:
    """Build the real planner graph backed by an in-memory checkpointer."""
    return build_planner_graph(MemorySaver())


def _iter_delta(values: dict[str, Any]) -> dict[str, Any]:
    """Capture a per-iteration delta from the checkpointer state values."""
    decision = values.get("decision")
    decision_dict: dict[str, Any] | None = None
    if decision is not None:
        if hasattr(decision, "model_dump"):
            decision_dict = decision.model_dump(mode="json")
        elif isinstance(decision, dict):
            decision_dict = dict(decision)
    return {
        "iterations": int(values.get("iterations", 0) or 0),
        "status": str(values.get("status", "running")),
        "decision_action": decision_dict.get("action") if decision_dict else None,
        "decision_target": decision_dict.get("target_field") if decision_dict else None,
        "last_calculation_status": values.get("last_calculation_status"),
        "notes_count": len(values.get("notes") or []),
    }


def _final_planner_state(graph: Any, thread_id: str) -> dict[str, Any]:
    """Serialize the final PlannerState from the checkpointer."""
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    values: dict[str, Any] = (
        dict(snapshot.values) if snapshot is not None and snapshot.values else {}
    )
    if not values:
        return {}
    # Reconstruct PlannerState from raw State dict so output uses the
    # canonical Pydantic shape with alias keys.
    model = PlannerState.model_validate(values)
    return json.loads(model.model_dump_json(by_alias=True))


def _capture_run(
    driver: Callable[[Any, Any], list[PlannerStepResult]],
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """Build a fresh graph, bind emitter, run ``driver``, return capture."""
    graph = _build_graph()
    conversation_id = uuid4()
    thread_id = planner_thread_id(conversation_id)

    events: list[str] = []
    token = planner_event_emitter.set(events.append)
    try:
        driver(graph, conversation_id)
    finally:
        planner_event_emitter.reset(token)

    iterations: list[dict[str, Any]] = []
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    if snapshot is not None and snapshot.values:
        iterations.append(_iter_delta(dict(snapshot.values)))

    final = _final_planner_state(graph, thread_id)
    return events, iterations, final


def _drive_happy(graph: Any, conversation_id: Any) -> list[PlannerStepResult]:
    """Ask one user question, accept the answer, finish."""
    target = "revenue_streams[0].price_per_unit"
    first = run_planner_step(
        graph,
        conversation_id=conversation_id,
        idea=_idea(),
        profile=_profile("generic"),
        prior_schema=None,
        user_message=None,
        previous_target_field=None,
    )
    if first.finalized or first.aborted:
        return [first]
    second = run_planner_step(
        graph,
        conversation_id=conversation_id,
        idea=None,
        profile=None,
        prior_schema=first.new_schema,
        user_message="49 USD/month",
        previous_target_field=target,
    )
    return [first, second]


def scenario_happy() -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    target = "revenue_streams[0].price_per_unit"
    _install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                PlannerDecision(
                    action="ask_user",
                    target_field=target,
                    user_question="What is your monthly subscription price?",
                    suggested_answers=["29", "49", "99"],
                    reasoning="need price",
                ),
                FieldEvidence(
                    value=49.0,
                    unit="USD/month",
                    confidence="high",
                    note="user supplied",
                ),
                PlannerDecision(action="finish", reasoning="all collected"),
            ]
        )
    )
    return _capture_run(_drive_happy)


def _drive_max_iters(graph: Any, conversation_id: Any) -> list[PlannerStepResult]:
    """Single step that hits the max-iters cap immediately."""
    result = run_planner_step(
        graph,
        conversation_id=conversation_id,
        idea=_idea(),
        profile=_profile("generic"),
        prior_schema=None,
        user_message=None,
        previous_target_field=None,
    )
    return [result]


def scenario_max_iters() -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """Set max_iters very low so the very first tick aborts."""
    # Force max_iters=0 via env so the first tick exceeds the cap.
    os.environ["VENTURESCOPE_PLANNER_MAX_ITERS"] = "0"
    get_planner_settings.cache_clear()
    _install_fake_llm(FakeLLMClient())
    try:
        return _capture_run(_drive_max_iters)
    finally:
        os.environ.pop("VENTURESCOPE_PLANNER_MAX_ITERS", None)
        get_planner_settings.cache_clear()


def _drive_llm_failure(graph: Any, conversation_id: Any) -> list[PlannerStepResult]:
    """Drive a single step; the empty FakeLLMClient queue raises in plan_node."""
    result = run_planner_step(
        graph,
        conversation_id=conversation_id,
        idea=_idea(),
        profile=_profile("generic"),
        prior_schema=None,
        user_message=None,
        previous_target_field=None,
    )
    return [result]


def scenario_llm_failure() -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """LLM call has no scripted response → planner emits finish on failure."""
    _install_fake_llm(FakeLLMClient())
    return _capture_run(_drive_llm_failure)


def _drive_calc_blocked(graph: Any, conversation_id: Any) -> list[PlannerStepResult]:
    """Drive one step; planner ask_user about a component field."""
    result = run_planner_step(
        graph,
        conversation_id=conversation_id,
        idea=_idea(),
        profile=_profile("subscription_recurring"),
        prior_schema=None,
        user_message=None,
        previous_target_field=None,
    )
    return [result]


def scenario_calc_blocked() -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """Planner asks a component question via the deterministic acquisition path."""
    target = "revenue_streams[0].variable_cost_per_unit"
    _install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                PlannerDecision(
                    action="ask_user",
                    target_field=target,
                    user_question="What is the platform fee?",
                    suggested_answers=["15%", "20%", "30%"],
                    reasoning="need component",
                ),
            ]
        )
    )
    return _capture_run(_drive_calc_blocked)


def _drive_search_no_obs(graph: Any, conversation_id: Any) -> list[PlannerStepResult]:
    """Drive one step where planner picks search; NoopSearch yields no observation."""
    result = run_planner_step(
        graph,
        conversation_id=conversation_id,
        idea=_idea(),
        profile=_profile("generic"),
        prior_schema=None,
        user_message=None,
        previous_target_field=None,
    )
    return [result]


def scenario_search_no_obs() -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """Planner emits a search decision; NoopSearch produces no observation."""
    target = "revenue_streams[0].price_per_unit"
    _install_fake_llm(
        FakeLLMClient(
            structured_responses=[
                PlannerDecision(
                    action="search",
                    target_field=target,
                    search_query="saas monthly subscription pricing 2026",
                    reasoning="probe pricing",
                ),
                # After search yields nothing, fall back to a finish so the
                # capture terminates deterministically.
                PlannerDecision(action="finish", reasoning="no data found"),
            ]
        )
    )
    return _capture_run(_drive_search_no_obs)


SCENARIO_FNS: dict[str, Callable[[], tuple[list[str], list[dict[str, Any]], dict[str, Any]]]] = {
    "happy": scenario_happy,
    "max_iters": scenario_max_iters,
    "llm_failure": scenario_llm_failure,
    "calc_blocked": scenario_calc_blocked,
    "search_no_obs": scenario_search_no_obs,
}


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    for name in SCENARIOS:
        _reset_caches()
        events, iterations, final_state = SCENARIO_FNS[name]()
        snapshot = {
            "scenario": name,
            "events": events,
            "iterations": iterations,
        }
        _write_json(FIXTURES_DIR / f"snapshot_{name}.json", snapshot)
        _write_json(FIXTURES_DIR / f"state_{name}.json", final_state)
        print(
            f"[capture] {name}: events={len(events)} iters={len(iterations)} "
            f"-> fixtures/snapshot_{name}.json + fixtures/state_{name}.json"
        )
    _reset_caches()


if __name__ == "__main__":
    main()
