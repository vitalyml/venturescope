from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from types import SimpleNamespace
from typing import Any, cast

import pytest

from venturescope.contracts import CalculatorRunStatus
from venturescope.planner import agent as planner_agent
from venturescope.planner.agent import (
    _acquisition_decision,
    _AcquisitionEarlyReturn,
    _apply_calculator_policy,
    _apply_retry_policy,
    _currency_decision,
    _enter_iteration,
    _IterationEarlyExit,
    _normalize_decision,
    _prepare_schema,
    _PreparedSchema,
    _region_decision,
    _RetryEarlyReturn,
)
from venturescope.planner.config import PlannerSettings, get_planner_settings
from venturescope.planner.schema import Action, Attempt, BusinessIdea, PlannerDecision, State


@pytest.fixture(autouse=True)
def _reset_planner_caches() -> Iterator[None]:
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()
    yield
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()


def _state(iterations: int = 0, status: str = "running") -> State:
    state = cast(
        State,
        cast(
            object,
            {
                "idea": BusinessIdea(
                    description="A subscription SaaS",
                    location="USA",
                    currency="USD",
                    today=date(2026, 5, 4),
                ),
                "schema": {},
                "profile_name": "generic",
                "terminology": {},
                "critical_parameters": [],
                "static_field_acquisition": {},
                "dynamic_decompositions": {},
                "decision": None,
                "last_observation": None,
                "last_user_answer": None,
                "notes": [],
                "attempts": {},
                "calculation_attempts": 0,
                "last_calculation_status": None,
                "last_calculation_errors": [],
                "iterations": iterations,
                "status": status,
            },
        ),
    )
    return state


def test_enter_iteration_normal_increment_emits_event(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(planner_agent, "_emit_event", events.append)
    monkeypatch.setattr(
        planner_agent,
        "get_planner_settings",
        lambda: PlannerSettings(max_iters=5),
    )

    state = _state()
    result = _enter_iteration(state)

    assert result is state
    assert state["iterations"] == 1
    assert events == ["🧠 planning step 1"]


def test_enter_iteration_aborted_increments_emits_then_early_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(planner_agent, "_emit_event", events.append)
    monkeypatch.setattr(
        planner_agent,
        "get_planner_settings",
        lambda: PlannerSettings(max_iters=5),
    )

    state = _state(status="aborted")
    result = _enter_iteration(state)

    assert isinstance(result, _IterationEarlyExit)
    assert state["iterations"] == 1
    assert events == ["🧠 planning step 1"]
    assert set(result.state.keys()) == {"decision", "iterations", "status"}
    assert isinstance(result.state["decision"], PlannerDecision)
    assert result.state["decision"].action == "finish"
    assert result.state["status"] == "aborted"
    assert result.state["iterations"] == 1


def test_enter_iteration_max_iters_increments_emits_then_early_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(planner_agent, "_emit_event", events.append)
    monkeypatch.setattr(
        planner_agent,
        "get_planner_settings",
        lambda: PlannerSettings(max_iters=0),
    )

    state = _state()
    result = _enter_iteration(state)

    assert isinstance(result, _IterationEarlyExit)
    assert state["iterations"] == 1
    assert events == ["🧠 planning step 1"]
    assert set(result.state.keys()) == {"decision", "iterations", "status"}
    assert isinstance(result.state["decision"], PlannerDecision)
    assert result.state["decision"].action == "finish"
    assert result.state["status"] == "running"
    assert result.state["iterations"] == 1


def test_enter_iteration_event_payload_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(planner_agent, "_emit_event", events.append)
    monkeypatch.setattr(
        planner_agent,
        "get_planner_settings",
        lambda: PlannerSettings(max_iters=5),
    )

    _ = _enter_iteration(_state(iterations=3))

    assert events == ["🧠 planning step 4"]


def test_tick_node_early_exit_preserves_head_delta_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        planner_agent,
        "get_planner_settings",
        lambda: PlannerSettings(max_iters=0),
    )

    state = _state()
    out = planner_agent.tick_node(state)

    assert out == {
        "decision": out["decision"],
        "iterations": 1,
        "status": "running",
        "decision_origin": None,
    }
    assert set(out.keys()) == {"decision", "iterations", "status", "decision_origin"}


def test_prepare_schema_proactive_decomposition_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_proactive(
        static: object,
        schema: object,
        dynamic: dict[str, list[dict[str, object]]],
        idea: object,
    ) -> dict[str, list[dict[str, object]]]:
        captured["static"] = static
        captured["schema"] = schema
        captured["dynamic_in"] = dynamic
        captured["idea"] = idea
        return {"core.foo": [{"key": "a"}]}

    monkeypatch.setattr(planner_agent, "_proactive_decompositions", fake_proactive)
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", lambda *_a, **_k: {})
    monkeypatch.setattr(planner_agent, "compose_ready_fields", lambda schema, *_a, **_k: schema)

    state = _state()
    prepared = _prepare_schema(state)

    assert prepared.dynamic_decomps == {"core.foo": [{"key": "a"}]}
    assert captured["static"] == {}
    assert captured["schema"] == {}
    assert captured["dynamic_in"] == {}
    assert captured["idea"] is state["idea"]


def test_prepare_schema_recipes_built_from_current_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipes_marker: dict[str, object] = {"core.x": object()}
    seen: dict[str, object] = {}

    def fake_proactive(*_a: object, **_k: object) -> dict[str, list[dict[str, object]]]:
        return {"core.x": [{"key": "k"}]}

    def fake_build(
        dynamic: dict[str, list[dict[str, object]]],
        static: object,
    ) -> dict[str, object]:
        seen["dynamic"] = dynamic
        seen["static"] = static
        return recipes_marker

    monkeypatch.setattr(planner_agent, "_proactive_decompositions", fake_proactive)
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", fake_build)
    monkeypatch.setattr(planner_agent, "compose_ready_fields", lambda schema, *_a, **_k: schema)

    state = _state()
    prepared = _prepare_schema(state)

    assert prepared.all_recipes is recipes_marker
    assert seen["dynamic"] == {"core.x": [{"key": "k"}]}
    assert seen["static"] == {}


def test_prepare_schema_composition_promotes_ready_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    composed: dict[str, object] = {"core.x": {"value": 42}}
    seen: dict[str, object] = {}

    def fake_compose(
        schema: dict[str, object],
        recipes: object,
        *,
        expected_currency: str | None,
    ) -> dict[str, object]:
        seen["schema_in"] = schema
        seen["recipes"] = recipes
        seen["currency"] = expected_currency
        return composed

    monkeypatch.setattr(planner_agent, "_proactive_decompositions", lambda *_a, **_k: {})
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", lambda *_a, **_k: {})
    monkeypatch.setattr(planner_agent, "compose_ready_fields", fake_compose)

    state = _state()
    prepared = _prepare_schema(state)

    assert prepared.schema_dict is composed
    assert prepared.schema_changed is True
    assert prepared.planning_state["schema"] is composed
    assert seen["schema_in"] == {}
    assert seen["currency"] == "USD"


def test_prepare_schema_returns_prepared_context_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_proactive_decompositions", lambda *_a, **_k: {"a": [{}]})
    recipes_marker: dict[str, object] = {}
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", lambda *_a, **_k: recipes_marker)
    monkeypatch.setattr(planner_agent, "compose_ready_fields", lambda schema, *_a, **_k: schema)

    state = _state()
    prepared = _prepare_schema(state)

    assert isinstance(prepared, _PreparedSchema)
    assert prepared.dynamic_decomps == {"a": [{}]}
    assert prepared.all_recipes is recipes_marker
    assert prepared.schema_dict == {}
    assert prepared.schema_changed is False
    assert prepared.planning_state["schema"] == {}
    assert prepared.planning_state["idea"] is state["idea"]
    assert prepared.planning_state["iterations"] == state["iterations"]


def test_prepare_schema_noop_when_nothing_to_compose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_compose(schema: dict[str, object], *_a: object, **_k: object) -> dict[str, object]:
        raise ValueError("boom")

    monkeypatch.setattr(planner_agent, "_proactive_decompositions", lambda *_a, **_k: {})
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", lambda *_a, **_k: {})
    monkeypatch.setattr(planner_agent, "compose_ready_fields", fake_compose)

    state = _state()
    prepared = _prepare_schema(state)

    assert prepared.schema_dict is state["schema"]
    assert prepared.schema_changed is False
    assert prepared.dynamic_decomps == {}
    assert prepared.planning_state["schema"] is state["schema"]


def test_region_decision_missing_returns_ask_user() -> None:
    state = _state()

    decision = _region_decision(state)

    assert isinstance(decision, PlannerDecision)
    assert decision.action == "ask_user"
    assert decision.target_field == "core.region"


def test_region_decision_present_returns_none() -> None:
    state = _state()
    state["schema"]["core"] = {
        "region": {
            "value": "USA",
            "source": "USER",
            "confidence": 1.0,
            "status": "FOUND",
        }
    }

    decision = _region_decision(state)

    assert decision is None


def test_region_decision_preserves_ancillary_fields() -> None:
    state = _state()

    decision = _region_decision(state)

    assert decision is not None
    assert decision.model_dump() == {
        "action": "ask_user",
        "target_field": "core.region",
        "search_query": None,
        "target_component": None,
        "user_question": (
            "Where is this business based? (Country or region — "
            "this anchors all the searches and currency defaults.)"
        ),
        "reasoning": "Confirm region before any value lookups so searches use the right market.",
        "suggested_answers": [],
    }


def test_currency_decision_missing_returns_ask_user() -> None:
    state = _state()

    decision = _currency_decision(state)

    assert isinstance(decision, PlannerDecision)
    assert decision.action == "ask_user"
    assert decision.target_field == "core.currency"


def test_currency_decision_present_returns_none() -> None:
    state = _state()
    state["schema"]["core"] = {
        "currency": {
            "value": "USD",
            "source": "USER",
            "confidence": 1.0,
            "status": "FOUND",
        }
    }

    decision = _currency_decision(state)

    assert decision is None


def test_currency_decision_preserves_ancillary_fields() -> None:
    state = _state()

    decision = _currency_decision(state)

    assert decision is not None
    assert decision.model_dump() == {
        "action": "ask_user",
        "target_field": "core.currency",
        "search_query": None,
        "target_component": None,
        "user_question": (
            "What reporting currency should I use for this business? (e.g. USD, EUR, RUB)"
        ),
        "reasoning": "Confirm reporting currency before any value lookups.",
        "suggested_answers": ["USD", "EUR", "GBP"],
    }


def test_currency_decision_independent_of_region() -> None:
    state_us = _state()
    state_us["schema"]["core"] = {
        "region": {
            "value": "USA",
            "source": "USER",
            "confidence": 1.0,
            "status": "FOUND",
        }
    }

    state_fr = _state()
    state_fr["schema"]["core"] = {
        "region": {
            "value": "France",
            "source": "USER",
            "confidence": 1.0,
            "status": "FOUND",
        }
    }

    decision_us = _currency_decision(state_us)
    decision_fr = _currency_decision(state_fr)

    assert decision_us is not None
    assert decision_fr is not None
    assert decision_us.model_dump() == decision_fr.model_dump()


def _prepared(
    *,
    schema_dict: dict[str, Any] | None = None,
    schema_changed: bool = False,
    dynamic_decomps: dict[str, list[dict[str, Any]]] | None = None,
    all_recipes: dict[str, Any] | None = None,
    planning_state: State | None = None,
) -> _PreparedSchema:
    return _PreparedSchema(
        dynamic_decomps=dict(dynamic_decomps or {}),
        all_recipes=dict(all_recipes or {}),
        schema_dict=schema_dict if schema_dict is not None else {},
        schema_changed=schema_changed,
        planning_state=planning_state if planning_state is not None else _state(),
    )


def test_acquisition_decision_calculation_cap_returns_aborted_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_profile_has_calculator", lambda _name: True)
    state = _state()
    state["calculation_attempts"] = 99
    state["last_calculation_status"] = CalculatorRunStatus.BLOCKED.value
    settings = PlannerSettings(max_calculation_attempts=3)
    prepared = _prepared(schema_dict={"a": 1}, schema_changed=True)

    result = _acquisition_decision(state, prepared, settings, iters=5)

    assert isinstance(result, _AcquisitionEarlyReturn)
    decision = result.state_delta["decision"]
    assert isinstance(decision, PlannerDecision)
    assert decision.action == "finish"
    assert "Calculation cap 3" in decision.reasoning
    assert result.state_delta["status"] == "aborted"
    assert result.state_delta["iterations"] == 5
    assert result.state_delta["schema"] == {"a": 1}


def test_acquisition_decision_successful_calculation_returns_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_profile_has_calculator", lambda _name: True)
    monkeypatch.setattr(planner_agent, "_successful_calculation_current", lambda _s: True)
    state = _state()
    settings = PlannerSettings()
    prepared = _prepared(schema_dict={"x": 2}, schema_changed=True)

    result = _acquisition_decision(state, prepared, settings, iters=7)

    assert isinstance(result, _AcquisitionEarlyReturn)
    decision = result.state_delta["decision"]
    assert decision.action == "finish"
    assert "calculator completed successfully" in decision.reasoning
    assert result.state_delta["status"] == "running"
    assert result.state_delta["iterations"] == 7
    assert result.state_delta["schema"] == {"x": 2}


def test_acquisition_decision_blocked_calculator_with_existing_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_profile_has_calculator", lambda _name: False)
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    task = SimpleNamespace(
        action="ask_user",
        target_field="core.x",
        target_component=None,
        query_or_question="What is x?",
        reasoning="needed for blocked field",
    )
    monkeypatch.setattr(planner_agent, "next_acquisition_task", lambda **_k: task)

    state = _state()
    state["last_calculation_status"] = CalculatorRunStatus.BLOCKED.value
    settings = PlannerSettings()
    prepared = _prepared(
        schema_dict={"core": {}},
        schema_changed=True,
        all_recipes={"core.x": object()},
    )

    result = _acquisition_decision(state, prepared, settings, iters=1)

    assert isinstance(result, _AcquisitionEarlyReturn)
    decision = result.state_delta["decision"]
    assert decision.action == "ask_user"
    assert decision.target_field == "core.x"
    assert result.state_delta["status"] == "running"
    assert result.state_delta["schema"] == {"core": {}}
    assert "dynamic_decompositions" not in result.state_delta


def test_acquisition_decision_blocked_calculator_without_recipe_triggers_decomposition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_profile_has_calculator", lambda _name: False)
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    calls: list[dict[str, Any]] = []

    def fake_next(**kw: object) -> object | None:
        calls.append(kw)
        return None

    monkeypatch.setattr(planner_agent, "next_acquisition_task", fake_next)
    monkeypatch.setattr(
        planner_agent,
        "_first_blocked_field_without_recipe",
        lambda _errors, _recipes: "core.blocked",
    )
    monkeypatch.setattr(
        planner_agent,
        "generate_decomposition",
        lambda _path, _idea, _llm, **_kw: [{"key": "part_a"}],
    )
    rebuilt = {"core.blocked.part_a": object()}
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", lambda _d, _s: rebuilt)
    monkeypatch.setattr(planner_agent, "_llm", lambda: object())
    monkeypatch.setattr(planner_agent, "iter_schema_leaves", lambda _s: [])
    monkeypatch.setattr(planner_agent, "missing_leaves", lambda _s: [])
    monkeypatch.setattr(
        planner_agent,
        "actionable_missing_fields",
        lambda _m, _r: ["core.blocked.part_a"],
    )
    monkeypatch.setattr(planner_agent, "acquisition_task_summary", lambda _r, _s: [])

    state = _state()
    state["last_calculation_status"] = CalculatorRunStatus.BLOCKED.value
    settings = PlannerSettings()
    prepared = _prepared(schema_dict={"core": {}}, schema_changed=False)

    result = _acquisition_decision(state, prepared, settings, iters=2)

    assert result is None
    assert prepared.dynamic_decomps == {"core.blocked": [{"key": "part_a"}]}
    assert prepared.all_recipes is rebuilt
    assert len(calls) == 2
    assert calls[1].get("only_field") == "core.blocked"


def test_acquisition_decision_generic_open_acquisition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_profile_has_calculator", lambda _name: False)
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    monkeypatch.setattr(planner_agent, "iter_schema_leaves", lambda _s: [])
    monkeypatch.setattr(planner_agent, "missing_leaves", lambda _s: [])
    monkeypatch.setattr(planner_agent, "actionable_missing_fields", lambda _m, _r: [])
    monkeypatch.setattr(
        planner_agent,
        "acquisition_task_summary",
        lambda _r, _s: [{"field": "core.q"}],
    )
    task = SimpleNamespace(
        action="search",
        target_field="core.q",
        target_component=None,
        query_or_question="search q",
        reasoning="open task",
    )
    monkeypatch.setattr(planner_agent, "next_acquisition_task", lambda **_k: task)

    state = _state()
    settings = PlannerSettings()
    prepared = _prepared(schema_changed=True, schema_dict={"core": {}})

    result = _acquisition_decision(state, prepared, settings, iters=3)

    assert isinstance(result, _AcquisitionEarlyReturn)
    decision = result.state_delta["decision"]
    assert decision.action == "search"
    assert decision.target_field == "core.q"
    assert result.state_delta["schema"] == {"core": {}}


def test_acquisition_decision_auto_finish_all_raw_inputs_collected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_profile_has_calculator", lambda _name: False)
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    monkeypatch.setattr(planner_agent, "iter_schema_leaves", lambda _s: [])
    monkeypatch.setattr(planner_agent, "missing_leaves", lambda _s: [])
    monkeypatch.setattr(planner_agent, "actionable_missing_fields", lambda _m, _r: [])
    monkeypatch.setattr(planner_agent, "acquisition_task_summary", lambda _r, _s: [])

    state = _state()
    settings = PlannerSettings()
    prepared = _prepared(schema_changed=False)

    result = _acquisition_decision(state, prepared, settings, iters=4)

    assert isinstance(result, _AcquisitionEarlyReturn)
    decision = result.state_delta["decision"]
    assert decision.action == "finish"
    assert decision.reasoning == "All raw inputs collected."
    assert result.state_delta["status"] == "running"
    assert "schema" not in result.state_delta


def test_acquisition_decision_returns_none_when_llm_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_profile_has_calculator", lambda _name: False)
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    monkeypatch.setattr(
        planner_agent,
        "iter_schema_leaves",
        lambda _s: [("core.x", {"value": None})],
    )
    monkeypatch.setattr(planner_agent, "is_derived_field", lambda _p, _r: False)
    monkeypatch.setattr(planner_agent, "field_source", lambda _p: "web")
    monkeypatch.setattr(planner_agent, "missing_leaves", lambda _s: ["core.x"])
    monkeypatch.setattr(planner_agent, "actionable_missing_fields", lambda _m, _r: ["core.x"])
    monkeypatch.setattr(planner_agent, "acquisition_task_summary", lambda _r, _s: [])

    state = _state()
    settings = PlannerSettings()
    prepared = _prepared(schema_dict={"core": {}})

    result = _acquisition_decision(state, prepared, settings, iters=8)

    assert result is None


def test_acquisition_decision_preserves_event_emissions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(planner_agent, "_emit_event", events.append)
    monkeypatch.setattr(planner_agent, "_profile_has_calculator", lambda _name: False)
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    monkeypatch.setattr(planner_agent, "next_acquisition_task", lambda **_k: None)
    monkeypatch.setattr(
        planner_agent,
        "_first_blocked_field_without_recipe",
        lambda _errors, _recipes: "core.blocked",
    )
    monkeypatch.setattr(
        planner_agent,
        "generate_decomposition",
        lambda _path, _idea, _llm, **_kw: [],
    )
    monkeypatch.setattr(planner_agent, "_llm", lambda: object())
    monkeypatch.setattr(planner_agent, "iter_schema_leaves", lambda _s: [])
    monkeypatch.setattr(planner_agent, "missing_leaves", lambda _s: [])
    monkeypatch.setattr(planner_agent, "actionable_missing_fields", lambda _m, _r: [])
    monkeypatch.setattr(planner_agent, "acquisition_task_summary", lambda _r, _s: [])

    state = _state()
    state["last_calculation_status"] = CalculatorRunStatus.BLOCKED.value
    settings = PlannerSettings()
    prepared = _prepared()

    _acquisition_decision(state, prepared, settings, iters=1)

    assert events == []


def _decision(
    action: Action = "ask_user",
    target_field: str | None = "core.x",
    target_component: str | None = None,
    search_query: str | None = None,
) -> PlannerDecision:
    return PlannerDecision(
        action=action,
        target_field=target_field,
        target_component=target_component,
        search_query=search_query,
        user_question="why?" if action == "ask_user" else None,
        reasoning="t",
    )


def test_normalize_decision_derived_direct_redirect_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewritten = _decision(
        action="search",
        target_field="core.x",
        target_component="part_a",
        search_query="q",
    )

    def fake_derived(_s: object, _r: object, _d: PlannerDecision) -> PlannerDecision:
        return rewritten

    monkeypatch.setattr(planner_agent, "_redirect_derived_direct_decision", fake_derived)
    monkeypatch.setattr(
        planner_agent,
        "_redirect_premature_ask_for_web_field",
        lambda _s, _r, d: d,
    )

    out = _normalize_decision(_state(), {}, _decision())

    assert out is rewritten
    assert out.target_component == "part_a"


def test_normalize_decision_premature_ask_redirect_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewritten = _decision(action="search", target_field="core.x", search_query="q")

    monkeypatch.setattr(
        planner_agent,
        "_redirect_derived_direct_decision",
        lambda _s, _r, d: d,
    )

    def fake_premature(_s: object, _r: object, _d: PlannerDecision) -> PlannerDecision:
        return rewritten

    monkeypatch.setattr(planner_agent, "_redirect_premature_ask_for_web_field", fake_premature)

    out = _normalize_decision(_state(), {}, _decision())

    assert out is rewritten
    assert out.action == "search"


def test_normalize_decision_both_redirects_applied_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    initial = _decision(action="ask_user", target_field="core.agg")
    after_derived = _decision(action="ask_user", target_field="core.agg", target_component="part_a")
    after_premature = _decision(
        action="search",
        target_field="core.agg",
        target_component="part_a",
        search_query="q",
    )

    def fake_derived(_s: object, _r: object, d: PlannerDecision) -> PlannerDecision:
        order.append("derived")
        assert d is initial
        return after_derived

    def fake_premature(_s: object, _r: object, d: PlannerDecision) -> PlannerDecision:
        order.append("premature")
        assert d is after_derived
        return after_premature

    monkeypatch.setattr(planner_agent, "_redirect_derived_direct_decision", fake_derived)
    monkeypatch.setattr(planner_agent, "_redirect_premature_ask_for_web_field", fake_premature)

    out = _normalize_decision(_state(), {}, initial)

    assert order == ["derived", "premature"]
    assert out is after_premature


def test_normalize_decision_noop_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planner_agent, "_redirect_derived_direct_decision", lambda _s, _r, d: d)
    monkeypatch.setattr(planner_agent, "_redirect_premature_ask_for_web_field", lambda _s, _r, d: d)

    initial = _decision(action="search", target_field="core.x", search_query="q")
    out = _normalize_decision(_state(), {}, initial)

    assert out is initial
    assert out.model_dump() == initial.model_dump()


def test_normalize_decision_does_not_rename_underlying_helpers() -> None:
    import ast
    import inspect

    source = inspect.getsource(planner_agent)
    module = ast.parse(source)
    top_level_funcs = {node.name for node in module.body if isinstance(node, ast.FunctionDef)}
    assert "_redirect_derived_direct_decision" in top_level_funcs
    assert "_redirect_premature_ask_for_web_field" in top_level_funcs
    assert callable(planner_agent._redirect_derived_direct_decision)
    assert callable(planner_agent._redirect_premature_ask_for_web_field)


def _search_decision(
    target_field: str = "core.x",
    target_component: str | None = None,
    search_query: str | None = "q1",
) -> PlannerDecision:
    return PlannerDecision(
        action="search",
        target_field=target_field,
        target_component=target_component,
        search_query=search_query,
        reasoning="t",
    )


def _ask_decision(
    target_field: str = "core.x",
    target_component: str | None = None,
) -> PlannerDecision:
    return PlannerDecision(
        action="ask_user",
        target_field=target_field,
        target_component=target_component,
        user_question="why?",
        reasoning="t",
    )


def _attempt(
    action: str = "search",
    target_field: str = "core.x",
    target_component: str | None = None,
    query: str | None = None,
) -> Attempt:
    return Attempt(
        iteration=1,
        action=cast(Any, action),
        target_field=target_field,
        target_component=target_component,
        query_or_question=query,
        outcome="no_data",
    )


def test_apply_retry_policy_search_cap_hit_with_component_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    captured: dict[str, Any] = {}

    def fake_next(**kw: Any) -> Any:
        captured.update(kw)
        return SimpleNamespace(
            action="ask_user",
            target_field="core.x",
            target_component="part_a",
            query_or_question="ask about part_a",
            reasoning="component task",
        )

    monkeypatch.setattr(planner_agent, "next_acquisition_task", fake_next)

    settings = PlannerSettings(max_attempts_per_field=2)
    state = _state()
    state["attempts"]["core.x#part_a"] = [
        _attempt(target_component="part_a", query="q1"),
        _attempt(target_component="part_a", query="q2"),
    ]
    decision = _search_decision(target_component="part_a", search_query="q1")

    result = _apply_retry_policy(
        state,
        decision,
        recipes={},
        settings=settings,
        iters=4,
        schema_changed=False,
        schema_dict={},
        planning_state=state,
    )

    assert isinstance(result, PlannerDecision)
    assert result.action == "ask_user"
    assert result.target_field == "core.x"
    assert result.target_component == "part_a"
    assert captured["only_field"] == "core.x"
    assert captured["max_attempts_per_field"] == 2


def test_apply_retry_policy_search_cap_hit_no_component_direct_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    monkeypatch.setattr(
        planner_agent,
        "next_acquisition_task",
        lambda **_k: pytest.fail("should not be called when target_component is None"),
    )

    settings = PlannerSettings(max_attempts_per_field=2)
    state = _state()
    state["attempts"]["core.x"] = [
        _attempt(query="q1"),
        _attempt(query="q2"),
    ]
    decision = _search_decision(target_component=None, search_query="q3")

    result = _apply_retry_policy(
        state,
        decision,
        recipes={},
        settings=settings,
        iters=4,
        schema_changed=False,
        schema_dict={},
        planning_state=state,
    )

    assert isinstance(result, PlannerDecision)
    assert result.action == "ask_user"
    assert result.target_field == "core.x"
    assert result.target_component is None
    assert result.reasoning == "Per-field search cap reached."
    assert result.user_question is not None
    assert "core.x" in result.user_question


def test_apply_retry_policy_search_cap_hit_no_component_no_ask_reflect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    monkeypatch.setattr(planner_agent, "next_acquisition_task", lambda **_k: None)

    settings = PlannerSettings(max_attempts_per_field=2)
    state = _state()
    state["attempts"]["core.x#part_a"] = [
        _attempt(target_component="part_a", query="q1"),
        _attempt(target_component="part_a", query="q2"),
    ]
    decision = _search_decision(target_component="part_a", search_query="q3")

    result = _apply_retry_policy(
        state,
        decision,
        recipes={},
        settings=settings,
        iters=4,
        schema_changed=False,
        schema_dict={},
        planning_state=state,
    )

    assert isinstance(result, PlannerDecision)
    assert result.action == "reflect"
    assert result.reasoning == "Search cap reached."


def test_apply_retry_policy_ask_cap_hit_returns_retry_early_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)

    settings = PlannerSettings(max_attempts_per_field=2)
    state = _state()
    state["attempts"]["core.x"] = [
        _attempt(action="ask_user"),
        _attempt(action="ask_user"),
    ]
    decision = _ask_decision()

    result_with_schema = _apply_retry_policy(
        state,
        decision,
        recipes={},
        settings=settings,
        iters=5,
        schema_changed=True,
        schema_dict={"core": {"x": 1}},
        planning_state=state,
    )

    assert isinstance(result_with_schema, _RetryEarlyReturn)
    delta = result_with_schema.state_delta
    assert delta["status"] == "aborted"
    assert delta["iterations"] == 5
    assert delta["schema"] == {"core": {"x": 1}}
    assert isinstance(delta["decision"], PlannerDecision)
    assert delta["decision"].action == "finish"
    assert "Ask-user cap" in delta["decision"].reasoning
    assert "core.x" in delta["decision"].reasoning

    result_without_schema = _apply_retry_policy(
        state,
        decision,
        recipes={},
        settings=settings,
        iters=5,
        schema_changed=False,
        schema_dict={"core": {"x": 1}},
        planning_state=state,
    )

    assert isinstance(result_without_schema, _RetryEarlyReturn)
    assert "schema" not in result_without_schema.state_delta


def test_apply_retry_policy_under_cap_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    monkeypatch.setattr(
        planner_agent,
        "next_acquisition_task",
        lambda **_k: pytest.fail("should not be called under cap"),
    )

    settings = PlannerSettings(max_attempts_per_field=3)
    state = _state()
    state["attempts"]["core.x"] = [_attempt(query="q1")]

    search_decision = _search_decision(search_query="q-new")
    out_search = _apply_retry_policy(
        state,
        search_decision,
        recipes={},
        settings=settings,
        iters=1,
        schema_changed=False,
        schema_dict={},
        planning_state=state,
    )
    assert out_search is search_decision

    ask_decision = _ask_decision()
    out_ask = _apply_retry_policy(
        state,
        ask_decision,
        recipes={},
        settings=settings,
        iters=1,
        schema_changed=False,
        schema_dict={},
        planning_state=state,
    )
    assert out_ask is ask_decision


def test_apply_retry_policy_other_action_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", lambda _s, d: d)
    monkeypatch.setattr(
        planner_agent,
        "next_acquisition_task",
        lambda **_k: pytest.fail("should not be called for non-search/non-ask actions"),
    )

    settings = PlannerSettings(max_attempts_per_field=1)
    state = _state()
    state["attempts"]["core.x"] = [
        _attempt(action="ask_user"),
        _attempt(action="ask_user"),
    ]

    for action in ("calculate", "reflect", "finish"):
        decision = PlannerDecision(action=cast(Action, action), reasoning="t")
        out = _apply_retry_policy(
            state,
            decision,
            recipes={},
            settings=settings,
            iters=1,
            schema_changed=False,
            schema_dict={},
            planning_state=state,
        )
        assert out is decision


def _calc_state(profile_name: str = "subscription_recurring") -> State:
    state = _state()
    state["profile_name"] = profile_name
    state["calculation_attempts"] = 0
    state["last_calculation_status"] = None
    state["schema"] = {}
    return state


def test_apply_calculator_policy_finish_to_calculate_when_applicable() -> None:
    state = _calc_state("subscription_recurring")
    decision = PlannerDecision(action="finish", reasoning="done")

    out = _apply_calculator_policy(state, decision)

    assert out.action == "calculate"
    assert "deterministic calculator" in out.reasoning


def test_apply_calculator_policy_finish_stays_finish_when_not_applicable() -> None:
    state = _calc_state("generic")
    decision = PlannerDecision(action="finish", reasoning="done")

    out = _apply_calculator_policy(state, decision)

    assert out is decision


def test_apply_calculator_policy_calculate_passthrough() -> None:
    state = _calc_state("subscription_recurring")
    decision = PlannerDecision(action="calculate", reasoning="go")

    out = _apply_calculator_policy(state, decision)

    assert out is decision


def test_apply_calculator_policy_other_actions_passthrough() -> None:
    state = _calc_state("subscription_recurring")
    decisions = [
        PlannerDecision(
            action=cast(Action, "search"),
            reasoning="t",
            target_field="core.revenue_streams",
            search_query="q",
        ),
        PlannerDecision(
            action=cast(Action, "ask_user"),
            reasoning="t",
            target_field="core.revenue_streams",
            user_question="why?",
        ),
        PlannerDecision(action=cast(Action, "reflect"), reasoning="t"),
    ]
    for decision in decisions:
        out = _apply_calculator_policy(state, decision)
        assert out is decision


def test_apply_calculator_policy_delegates_to_adjust_calculation_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[State, PlannerDecision]] = []
    sentinel = PlannerDecision(action="reflect", reasoning="sentinel")

    def _spy(state: State, decision: PlannerDecision) -> PlannerDecision:
        calls.append((state, decision))
        return sentinel

    monkeypatch.setattr(planner_agent, "_adjust_calculation_decision", _spy)

    state = _calc_state("subscription_recurring")
    decision = PlannerDecision(action="finish", reasoning="done")

    out = _apply_calculator_policy(state, decision)

    assert out is sentinel
    assert len(calls) == 1
    assert calls[0][0] is state
    assert calls[0][1] is decision


def test_apply_calculator_policy_remains_origin_agnostic() -> None:
    base = _calc_state("subscription_recurring")
    decision = PlannerDecision(action="finish", reasoning="done")

    without_origin = _apply_calculator_policy(base, decision)

    with_origin = _calc_state("subscription_recurring")
    cast(dict[str, Any], cast(object, with_origin))["decision_origin"] = "llm"
    out_llm = _apply_calculator_policy(with_origin, decision)

    with_origin_det = _calc_state("subscription_recurring")
    cast(dict[str, Any], cast(object, with_origin_det))["decision_origin"] = "deterministic"
    out_det = _apply_calculator_policy(with_origin_det, decision)

    assert without_origin.action == "calculate"
    assert out_llm.action == "calculate"
    assert out_det.action == "calculate"
    assert without_origin.reasoning == out_llm.reasoning == out_det.reasoning
