from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import MemorySaver

import venturescope.search as _venturescope_search
from venturescope import config as app_config
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.planner import (
    PlannerStepResult,
    build_planner_graph,
    planner_thread_id,
)
from venturescope.planner import agent as planner_agent
from venturescope.planner.config import get_planner_settings
from venturescope.planner.schema import FieldEvidence, PlannerDecision, PlannerState
from venturescope.planner.search import NoopSearch
from venturescope.search.schema import SearchTelemetry

from . import _capture_snapshots as capture

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SCENARIOS = ("happy", "max_iters", "llm_failure", "calc_blocked", "search_no_obs")

# Core PlannerState keys that must be present in every serialized state
# fixture regardless of scenario outcome.
REQUIRED_STATE_KEYS = frozenset(
    {
        "idea",
        "schema",
        "profile_name",
        "iterations",
        "status",
    }
)

# Keys that every per-iteration delta entry in the snapshot must expose.
REQUIRED_ITER_DELTA_KEYS = frozenset(
    {
        "iterations",
        "status",
        "decision_action",
        "decision_target",
        "last_calculation_status",
        "notes_count",
    }
)

_ORIGINAL_LLM = planner_agent._llm
_ORIGINAL_SEARCH = planner_agent._search
_ORIGINAL_SEARCH_FIELD = _venturescope_search.search_field


def _no_data_search_field(**_kwargs: Any) -> tuple[Any, SearchTelemetry]:
    return (None, SearchTelemetry(finish_reason="upstream_failure", error="stubbed"))


@pytest.fixture(autouse=True)
def _reset_planner_caches(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("VENTURESCOPE_PLANNER_MAX_ITERS", raising=False)
    _reset_caches()
    yield
    _reset_caches()


def _reset_caches() -> None:
    planner_agent._llm = _ORIGINAL_LLM  # type: ignore[assignment]
    planner_agent._search = _ORIGINAL_SEARCH  # type: ignore[assignment]
    _venturescope_search.search_field = _ORIGINAL_SEARCH_FIELD  # type: ignore[assignment]
    if hasattr(planner_agent._llm, "cache_clear"):
        planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()
    app_config.get_settings.cache_clear()


def _install_fake_llm(client: FakeLLMClient) -> None:
    app_config.get_settings.cache_clear()
    if hasattr(planner_agent._llm, "cache_clear"):
        planner_agent._llm.cache_clear()
    planner_agent._llm = lambda: client  # type: ignore[assignment]
    # Vestigial NoopSearch stub for the legacy ``_search()`` factory still
    # used by ``_fetch_u_plus_ref_benchmark`` until MR2 Step 2.
    planner_agent._search = lambda: NoopSearch()  # type: ignore[assignment]
    _venturescope_search.search_field = _no_data_search_field  # type: ignore[assignment]


def _build_graph() -> Any:
    return build_planner_graph(MemorySaver())


def _iter_delta(values: dict[str, Any]) -> dict[str, Any]:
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
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    values: dict[str, Any] = (
        dict(snapshot.values) if snapshot is not None and snapshot.values else {}
    )
    if not values:
        return {}
    model = PlannerState.model_validate(values)
    return json.loads(model.model_dump_json(by_alias=True))


def _fixture_snapshot(scenario: str) -> dict[str, Any]:
    path = FIXTURES_DIR / f"snapshot_{scenario}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _fixture_state(scenario: str) -> dict[str, Any]:
    path = FIXTURES_DIR / f"state_{scenario}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _capture_run(
    driver: Callable[[Any, Any], list[PlannerStepResult]],
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    graph = _build_graph()
    conversation_id = uuid4()
    thread_id = planner_thread_id(conversation_id)

    events: list[str] = []
    token = planner_agent.planner_event_emitter.set(events.append)
    try:
        _ = driver(graph, conversation_id)
    finally:
        planner_agent.planner_event_emitter.reset(token)

    iterations: list[dict[str, Any]] = []
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    if snapshot is not None and snapshot.values:
        iterations.append(_iter_delta(dict(snapshot.values)))

    final = _final_planner_state(graph, thread_id)
    return events, iterations, final


def _run_scenario(
    scenario: str,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    if scenario == "max_iters":
        monkeypatch.setenv("VENTURESCOPE_PLANNER_MAX_ITERS", "0")
        get_planner_settings.cache_clear()
        _install_fake_llm(FakeLLMClient())
        return _capture_run(capture._drive_max_iters)
    if scenario == "llm_failure":
        _install_fake_llm(FakeLLMClient())
        return _capture_run(capture._drive_llm_failure)
    if scenario == "happy":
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
        return _capture_run(capture._drive_happy)
    if scenario == "calc_blocked":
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
        return _capture_run(capture._drive_calc_blocked)
    if scenario == "search_no_obs":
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
                    PlannerDecision(action="finish", reasoning="no data found"),
                ]
            )
        )
        return _capture_run(capture._drive_search_no_obs)
    raise AssertionError(f"unknown scenario: {scenario}")


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_snapshot_fixture_exists_and_is_well_formed(scenario: str) -> None:
    path = FIXTURES_DIR / f"snapshot_{scenario}.json"
    assert path.is_file(), f"missing snapshot fixture: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["scenario"] == scenario
    assert isinstance(data["events"], list)
    for event in data["events"]:
        assert isinstance(event, str)
    assert isinstance(data["iterations"], list)
    assert len(data["iterations"]) >= 1
    for delta in data["iterations"]:
        assert isinstance(delta, dict)
        missing = REQUIRED_ITER_DELTA_KEYS - delta.keys()
        assert not missing, f"iteration delta missing keys: {sorted(missing)}"
        assert isinstance(delta["iterations"], int)
        assert isinstance(delta["status"], str)
        assert isinstance(delta["notes_count"], int)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_state_fixture_exists_and_is_well_formed(scenario: str) -> None:
    path = FIXTURES_DIR / f"state_{scenario}.json"
    assert path.is_file(), f"missing state fixture: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    missing = REQUIRED_STATE_KEYS - data.keys()
    assert not missing, f"state fixture missing PlannerState keys: {sorted(missing)}"
    assert isinstance(data["iterations"], int)
    assert isinstance(data["status"], str)
    assert isinstance(data["profile_name"], str)
    # ``schema`` is the serialized BusinessDocument under the by_alias dump.
    assert isinstance(data["schema"], dict)
    assert isinstance(data["idea"], dict)


@pytest.mark.parametrize(
    ("scenario", "expected_status"),
    [
        ("happy", "done"),
        ("max_iters", "aborted"),
        ("llm_failure", "done"),
        ("calc_blocked", "done"),
        ("search_no_obs", "done"),
    ],
)
def test_state_fixture_terminal_status(scenario: str, expected_status: str) -> None:
    """Each scenario must reach its expected terminal status."""
    path = FIXTURES_DIR / f"state_{scenario}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["status"] == expected_status, (
        f"{scenario}: expected status={expected_status}, got {data['status']}"
    )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_iteration_sequence_parity(scenario: str, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = _fixture_snapshot(scenario)["iterations"]

    _events, actual, _final_state = _run_scenario(scenario, monkeypatch)

    assert actual == expected


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_resume_pre_refactor_state(scenario: str) -> None:
    expected_snapshot = _fixture_snapshot(scenario)
    state_payload = _fixture_state(scenario)

    assert "decision_origin" not in state_payload
    restored = PlannerState.model_validate(state_payload)
    restored_payload = json.loads(restored.model_dump_json(by_alias=True))

    assert restored_payload["decision_origin"] is None
    assert restored_payload["iterations"] == state_payload["iterations"]
    assert restored_payload["status"] == state_payload["status"]

    expected_final = expected_snapshot["iterations"][-1]
    restored_decision = restored_payload.get("decision") or {}
    assert restored_decision.get("action") == expected_final["decision_action"]
    assert restored_decision.get("target_field") == expected_final["decision_target"]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_event_payload_parity(scenario: str, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = _fixture_snapshot(scenario)["events"]

    actual, _iterations, _final_state = _run_scenario(scenario, monkeypatch)

    assert actual == expected
