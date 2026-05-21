from __future__ import annotations

import ast
import inspect
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import cast

import pytest

from venturescope.contracts.profiles import load_profile_spec
from venturescope.llm.errors import LLMError
from venturescope.planner import agent as planner_agent
from venturescope.planner.agent import (
    acquisition_gate_node,
    acquisition_route,
    bootstrap_gate_node,
    bootstrap_route,
    decision_policy_node,
    dispatch,
    prepare_context_node,
    prepare_context_route,
    tick_node,
    tick_route,
)
from venturescope.planner.config import PlannerSettings, get_planner_settings
from venturescope.planner.schema import BusinessIdea, PlannerDecision, PlannerState, State

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _reset_planner_caches() -> Iterator[None]:
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()
    yield
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()


def _state(iterations: int = 0, status: str = "running") -> State:
    return cast(
        State,
        cast(
            object,
            {
                "idea": BusinessIdea(
                    description="A subscription SaaS",
                    location="USA",
                    currency="USD",
                    today=date(2026, 5, 4),
                    business_tier="indie",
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


def _function_ast(name: str) -> ast.FunctionDef:
    tree = ast.parse(inspect.getsource(planner_agent))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function not found: {name}")


def test_tick_continue_increments_and_emits(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(planner_agent, "_emit_event", events.append)
    monkeypatch.setattr(planner_agent, "get_planner_settings", lambda: PlannerSettings(max_iters=5))

    state = _state()
    out = tick_node(state)

    assert out is state
    assert out["iterations"] == 1
    assert events == ["🧠 planning step 1"]
    assert tick_route(out) == "bootstrap_gate"


def test_tick_max_iters_increments_emits_then_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(planner_agent, "_emit_event", events.append)
    monkeypatch.setattr(planner_agent, "get_planner_settings", lambda: PlannerSettings(max_iters=0))

    out = tick_node(_state())

    assert out["iterations"] == 1
    assert out["status"] == "running"
    assert out["decision"] is not None
    assert out["decision"].action == "finish"
    assert events == ["🧠 planning step 1"]
    assert tick_route(out) == "finish"


def test_tick_aborted_increments_emits_then_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(planner_agent, "_emit_event", events.append)
    monkeypatch.setattr(planner_agent, "get_planner_settings", lambda: PlannerSettings(max_iters=5))

    out = tick_node(_state(status="aborted"))

    assert out["iterations"] == 1
    assert out["status"] == "aborted"
    assert out["decision"] is not None
    assert out["decision"].action == "finish"
    assert events == ["🧠 planning step 1"]
    assert tick_route(out) == "finish"


def test_tick_continue_clears_stale_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    def emit_noop(_message: str) -> None:
        return None

    monkeypatch.setattr(planner_agent, "_emit_event", emit_noop)
    monkeypatch.setattr(planner_agent, "get_planner_settings", lambda: PlannerSettings(max_iters=5))
    state = _state()
    state["decision"] = PlannerDecision(action="finish", reasoning="stale")

    out = tick_node(state)

    assert out["decision"] is None
    assert tick_route(out) == "bootstrap_gate"


def test_tick_route_is_pure() -> None:
    node = _function_ast("tick_route")
    forbidden_reads = {"iteration", "max_iters", "aborted"}
    for child in ast.walk(node):
        if isinstance(child, ast.Assign | ast.AugAssign):
            targets: list[ast.expr]
            if isinstance(child, ast.Assign):
                targets = list(child.targets)
            else:
                targets = [child.target]
            assert not any(isinstance(target, ast.Subscript | ast.Attribute) for target in targets)
        if isinstance(child, ast.Constant) and child.value in forbidden_reads:
            raise AssertionError(f"tick_route reads forbidden state key {child.value!r}")


def test_graph_entrypoint_starts_at_tick() -> None:
    source = inspect.getsource(planner_agent._build_state_graph)
    assert 'builder.add_edge(START, "tick")' in source
    assert 'builder.add_edge(START, "plan")' not in source


def test_action_nodes_loop_back_to_tick() -> None:
    source = inspect.getsource(planner_agent._build_state_graph)
    assert '"plan": "tick"' in source
    for edge in (
        'builder.add_edge("observe", "tick")',
        'builder.add_edge("calculate", "tick")',
        'builder.add_edge("observe_user", "tick")',
        'builder.add_edge("reflect", "tick")',
    ):
        assert edge in source
    for edge in (
        'builder.add_edge("observe", "plan")',
        'builder.add_edge("calculate", "plan")',
        'builder.add_edge("observe_user", "plan")',
        'builder.add_edge("reflect", "plan")',
    ):
        assert edge not in source


def test_bootstrap_gate_region_needed_routes_to_ask_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    region_decision = PlannerDecision(
        action="ask_user",
        target_field="core.region",
        user_question="Where is the business based?",
        reasoning="Need region.",
    )
    currency_called = False

    def _currency_stub(state: State) -> PlannerDecision | None:
        nonlocal currency_called
        currency_called = True
        return None

    monkeypatch.setattr(planner_agent, "_region_decision", lambda state: region_decision)
    monkeypatch.setattr(planner_agent, "_currency_decision", _currency_stub)

    state = _state()
    out = bootstrap_gate_node(state)

    assert out is state
    assert out["decision"] is region_decision
    assert currency_called is False
    assert bootstrap_route(out) == "ask_user"


def test_bootstrap_gate_currency_needed_routes_to_ask_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    currency_decision = PlannerDecision(
        action="ask_user",
        target_field="core.currency",
        user_question="What currency?",
        reasoning="Need currency.",
    )
    monkeypatch.setattr(planner_agent, "_region_decision", lambda state: None)
    monkeypatch.setattr(planner_agent, "_currency_decision", lambda state: currency_decision)

    state = _state()
    out = bootstrap_gate_node(state)

    assert out is state
    assert out["decision"] is currency_decision
    assert bootstrap_route(out) == "ask_user"


def test_bootstrap_gate_both_satisfied_routes_onward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_region_decision", lambda state: None)
    monkeypatch.setattr(planner_agent, "_currency_decision", lambda state: None)
    monkeypatch.setattr(planner_agent, "_tier_decision", lambda state: None)

    state = _state()
    out = bootstrap_gate_node(state)

    assert out is state
    assert out.get("decision") is None
    assert bootstrap_route(out) == "prepare_context"


def test_bootstrap_gate_reentry_after_user_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate cycle: ask_user → observe_user (writes answer into state) → tick
    # (clears stale decision) → bootstrap_gate. With the answer now present the
    # gate must route onward to "prepare_context" rather than re-asking.
    call_log: list[str] = []

    def _region_stub(state: State) -> PlannerDecision | None:
        call_log.append("region")
        # Region answer is now recorded on the schema.
        core = state.get("schema", {}).get("core")
        if isinstance(core, dict) and isinstance(core.get("region"), dict):
            if core["region"].get("value"):
                return None
        return PlannerDecision(
            action="ask_user",
            target_field="core.region",
            user_question="Where is the business based?",
            reasoning="Need region.",
        )

    def _currency_stub(state: State) -> PlannerDecision | None:
        call_log.append("currency")
        return None

    def _tier_stub(state: State) -> PlannerDecision | None:
        call_log.append("tier")
        return None

    monkeypatch.setattr(planner_agent, "_region_decision", _region_stub)
    monkeypatch.setattr(planner_agent, "_currency_decision", _currency_stub)
    monkeypatch.setattr(planner_agent, "_tier_decision", _tier_stub)

    state = _state()
    state["schema"] = {"core": {"region": {"value": "USA"}}}
    state["decision"] = None  # tick_node already cleared stale decision

    out = bootstrap_gate_node(state)

    assert out.get("decision") is None
    assert bootstrap_route(out) == "prepare_context"
    assert call_log == ["region", "currency", "tier"]


def test_bootstrap_route_is_pure() -> None:
    node = _function_ast("bootstrap_route")
    for child in ast.walk(node):
        if isinstance(child, ast.Assign | ast.AugAssign):
            targets: list[ast.expr]
            if isinstance(child, ast.Assign):
                targets = list(child.targets)
            else:
                targets = [child.target]
            assert not any(isinstance(target, ast.Subscript | ast.Attribute) for target in targets)


def test_prepare_context_decomposition_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_proactive(
        static: object,
        schema: object,
        dynamic: dict[str, list[dict[str, object]]],
        idea: object,
    ) -> dict[str, list[dict[str, object]]]:
        captured["dynamic_in"] = dynamic
        return {"core.foo": [{"key": "a"}]}

    monkeypatch.setattr(planner_agent, "_proactive_decompositions", fake_proactive)
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", lambda *_a, **_k: {})
    monkeypatch.setattr(planner_agent, "compose_ready_fields", lambda schema, *_a, **_k: schema)

    state = _state()
    out = prepare_context_node(state)

    assert out is state
    assert out["dynamic_decompositions"] == {"core.foo": [{"key": "a"}]}
    assert captured["dynamic_in"] == {}
    assert prepare_context_route(out) == "acquisition_gate"


def test_prepare_context_recipes_built_from_current_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}
    recipes_marker: dict[str, object] = {"core.x": object()}

    def fake_build(
        dynamic: dict[str, list[dict[str, object]]],
        static: object,
    ) -> dict[str, object]:
        seen["dynamic"] = dynamic
        seen["static"] = static
        return recipes_marker

    monkeypatch.setattr(
        planner_agent, "_proactive_decompositions", lambda *_a, **_k: {"core.x": [{"key": "k"}]}
    )
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", fake_build)
    monkeypatch.setattr(planner_agent, "compose_ready_fields", lambda schema, *_a, **_k: schema)

    state = _state()
    out = prepare_context_node(state)

    assert seen["dynamic"] == {"core.x": [{"key": "k"}]}
    assert seen["static"] == {}
    assert out["dynamic_decompositions"] == {"core.x": [{"key": "k"}]}
    assert prepare_context_route(out) == "acquisition_gate"


def test_prepare_context_composition_promotes_ready_fields(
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
        seen["currency"] = expected_currency
        return composed

    monkeypatch.setattr(planner_agent, "_proactive_decompositions", lambda *_a, **_k: {})
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", lambda *_a, **_k: {})
    monkeypatch.setattr(planner_agent, "compose_ready_fields", fake_compose)

    state = _state()
    out = prepare_context_node(state)

    assert out["schema"] is composed
    assert seen["schema_in"] == {}
    assert seen["currency"] == "USD"
    assert prepare_context_route(out) == "acquisition_gate"


def test_prepare_context_preserves_prepared_context_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipes_marker: dict[str, object] = {"r": object()}
    composed: dict[str, object] = {"composed": True}

    monkeypatch.setattr(
        planner_agent, "_proactive_decompositions", lambda *_a, **_k: {"d": [{"k": "v"}]}
    )
    monkeypatch.setattr(planner_agent, "build_dynamic_recipes", lambda *_a, **_k: recipes_marker)
    monkeypatch.setattr(planner_agent, "compose_ready_fields", lambda *_a, **_k: composed)

    helper_state = _state()
    helper_prepared = planner_agent._prepare_schema(helper_state)

    node_state = _state()
    out = prepare_context_node(node_state)

    assert out["dynamic_decompositions"] == helper_prepared.dynamic_decomps
    assert out["schema"] == helper_prepared.schema_dict
    assert prepare_context_route(out) == "acquisition_gate"


def test_prepare_context_route_is_pure() -> None:
    node = _function_ast("prepare_context_route")
    forbidden_calls = {"_emit_event", "_emit", "_emit_structured"}
    for child in ast.walk(node):
        if isinstance(child, ast.Assign | ast.AugAssign):
            targets: list[ast.expr]
            if isinstance(child, ast.Assign):
                targets = list(child.targets)
            else:
                targets = [child.target]
            assert not any(isinstance(target, ast.Subscript | ast.Attribute) for target in targets)
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                assert func.id not in forbidden_calls
            elif isinstance(func, ast.Attribute):
                assert func.attr not in forbidden_calls


def test_acquisition_gate_blocked_calc_applies_early_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delta = {
        "decision": PlannerDecision(
            action="ask_user",
            target_field="core.x",
            user_question="What is x?",
            reasoning="blocked calculator input",
        ),
        "iterations": 3,
        "status": "running",
        "schema": {"core": {"x": {"value": None}}},
        "dynamic_decompositions": {"core.x": [{"key": "part_a"}]},
    }
    monkeypatch.setattr(
        planner_agent,
        "_acquisition_decision",
        lambda *_a, **_k: planner_agent._AcquisitionEarlyReturn(state_delta=delta),
    )
    monkeypatch.setattr(planner_agent, "_llm", lambda: pytest.fail("LLM must not be called"))

    state = _state(iterations=3)
    out = acquisition_gate_node(state)
    policy_out = decision_policy_node(out)

    assert out is state
    for key, value in delta.items():
        assert out[key] == value  # type: ignore[literal-required]
    policy_decision = policy_out["decision"]
    assert policy_decision is not None
    assert policy_decision.action == "ask_user"


def test_acquisition_gate_auto_finish_applies_early_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decision = PlannerDecision(action="finish", reasoning="All raw inputs collected.")
    delta = {"decision": decision, "iterations": 4, "status": "running"}
    monkeypatch.setattr(
        planner_agent,
        "_acquisition_decision",
        lambda *_a, **_k: planner_agent._AcquisitionEarlyReturn(state_delta=delta),
    )

    state = _state(iterations=4)
    out = acquisition_gate_node(state)

    assert out is state
    assert out["decision"] is decision
    assert out["iterations"] == 4
    assert out["status"] == "running"


def test_acquisition_gate_no_deterministic_decision_allows_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        def structured(self, *_args: object, **_kwargs: object) -> PlannerDecision:
            self.calls += 1
            return PlannerDecision(action="finish", reasoning="llm finish")

    fake_llm = FakeLLM()
    monkeypatch.setattr(planner_agent, "_acquisition_decision", lambda *_a, **_k: None)
    monkeypatch.setattr(planner_agent, "planner_prompt", lambda **_k: ("system", "user"))
    monkeypatch.setattr(planner_agent, "_llm", lambda: fake_llm)

    state = _state()
    out = acquisition_gate_node(state)
    assert out["decision"] is None

    plan_out = planner_agent.plan_node(out)

    assert fake_llm.calls == 1
    decision = plan_out["decision"]
    assert decision is not None
    assert decision.reasoning == "llm finish"


def test_acquisition_route_placeholder_converges_to_plan_node() -> None:
    state = _state()
    assert acquisition_route(state) == "llm_plan"

    state["decision"] = PlannerDecision(action="finish", reasoning="deterministic")
    assert acquisition_route(state) == "decision_policy"


def test_acquisition_route_is_pure() -> None:
    node = _function_ast("acquisition_route")
    forbidden_calls = {"_emit_event", "_emit", "_emit_structured"}
    for child in ast.walk(node):
        if isinstance(child, ast.Assign | ast.AugAssign):
            targets: list[ast.expr]
            if isinstance(child, ast.Assign):
                targets = list(child.targets)
            else:
                targets = [child.target]
            assert not any(isinstance(target, ast.Subscript | ast.Attribute) for target in targets)
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                assert func.id not in forbidden_calls
            elif isinstance(func, ast.Attribute):
                assert func.attr not in forbidden_calls


def test_tick_clears_stale_decision_before_acquisition_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def emit_noop(_message: str) -> None:
        return None

    monkeypatch.setattr(planner_agent, "_emit_event", emit_noop)
    monkeypatch.setattr(planner_agent, "get_planner_settings", lambda: PlannerSettings(max_iters=5))
    monkeypatch.setattr(planner_agent, "_acquisition_decision", lambda *_a, **_k: None)

    state = _state()
    state["decision"] = PlannerDecision(action="finish", reasoning="stale")

    ticked = tick_node(state)
    out = acquisition_gate_node(ticked)

    assert ticked["decision"] is None
    assert out["decision"] is None


def test_decision_origin_llm_success_sets_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeLLM:
        def structured(self, *_args: object, **_kwargs: object) -> PlannerDecision:
            assert state.get("decision_origin") is None
            return PlannerDecision(action="finish", reasoning="llm finish")

    state = _state(iterations=1)
    monkeypatch.setattr(planner_agent, "planner_prompt", lambda **_k: ("system", "user"))
    monkeypatch.setattr(planner_agent, "_llm", lambda: FakeLLM())

    out = planner_agent.plan_node(state)

    assert state.get("decision_origin") == "llm"
    decision = out["decision"]
    assert decision is not None
    assert decision.reasoning == "llm finish"


def test_decision_origin_llm_failure_sets_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingLLM:
        def structured(self, *_args: object, **_kwargs: object) -> PlannerDecision:
            raise LLMError("scripted failure")

    state = _state(iterations=1)
    monkeypatch.setattr(planner_agent, "planner_prompt", lambda **_k: ("system", "user"))
    monkeypatch.setattr(planner_agent, "_llm", lambda: FailingLLM())

    out = planner_agent.plan_node(state)

    assert state.get("decision_origin") == "llm_error"
    decision = out["decision"]
    assert decision is not None
    assert decision.action == "finish"
    assert "scripted failure" in decision.reasoning


def test_tick_resets_decision_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planner_agent, "_emit_event", lambda _message: None)
    monkeypatch.setattr(planner_agent, "get_planner_settings", lambda: PlannerSettings(max_iters=5))

    state = _state()
    state["decision_origin"] = "llm"

    out = tick_node(state)

    assert out.get("decision_origin") is None


def test_acquisition_gate_sets_decision_origin_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decision = PlannerDecision(action="finish", reasoning="deterministic")
    delta = {"decision": decision, "iterations": 2, "status": "running"}
    monkeypatch.setattr(
        planner_agent,
        "_acquisition_decision",
        lambda *_a, **_k: planner_agent._AcquisitionEarlyReturn(state_delta=delta),
    )

    state = _state(iterations=2)
    out = acquisition_gate_node(state)

    assert out["decision"] is decision
    assert out.get("decision_origin") == "deterministic"


def test_llm_plan_lazy_decomposition_still_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    target = "revenue_streams[0].variable_cost_per_unit"
    profile_spec = load_profile_spec("subscription_recurring")
    state = _state(iterations=1)
    state["profile_name"] = "subscription_recurring"
    state["static_field_acquisition"] = {
        path: recipe.model_dump(mode="json")
        for path, recipe in profile_spec.field_acquisition.items()
    }
    state["dynamic_decompositions"] = {}

    monkeypatch.setattr(planner_agent, "planner_prompt", lambda **_k: ("system", "user"))
    monkeypatch.setattr(
        planner_agent,
        "_llm",
        lambda: type(
            "FakeLLM",
            (),
            {
                "structured": lambda self, *_a, **_k: PlannerDecision(
                    action="ask_user",
                    target_field=target,
                    user_question="What is the variable cost?",
                    reasoning="need aggregate",
                )
            },
        )(),
    )
    monkeypatch.setattr(
        planner_agent,
        "generate_decomposition",
        lambda path, *_a, **_k: [{"key": "platform_fee", "label": "Platform fee"}],
    )

    out = planner_agent.plan_node(state)

    assert state.get("decision_origin") == "llm"
    assert out["dynamic_decompositions"] == {
        target: [{"key": "platform_fee", "label": "Platform fee"}]
    }


test_llm_plan_lazy_decomposition_still_fires.__dict__["decision_origin"] = True


def test_planner_state_round_trips_decision_origin() -> None:
    missing_payload = json.loads(
        (FIXTURES_DIR / "state_llm_failure.json").read_text(encoding="utf-8")
    )
    missing = PlannerState.model_validate(missing_payload)
    assert missing.decision_origin is None

    explicit_payload = {**missing_payload, "decision_origin": "llm"}
    explicit = PlannerState.model_validate(explicit_payload)
    serialized = json.loads(explicit.model_dump_json(by_alias=True))

    assert serialized["decision_origin"] == "llm"
    assert PlannerState.model_validate(serialized).decision_origin == "llm"


def test_dispatch_routes_search() -> None:
    state = _state()
    state["decision"] = PlannerDecision(
        action="search",
        target_field="core.x",
        search_query="query",
    )

    assert dispatch(state) == "search"


def test_dispatch_routes_ask_user() -> None:
    state = _state()
    state["decision"] = PlannerDecision(
        action="ask_user",
        target_field="core.x",
        user_question="What is x?",
    )

    assert dispatch(state) == "ask_user"


def test_dispatch_routes_reflect() -> None:
    state = _state()
    state["decision"] = PlannerDecision(action="reflect", reasoning="inspect")

    assert dispatch(state) == "reflect"


def test_dispatch_routes_calculate() -> None:
    state = _state()
    state["decision"] = PlannerDecision(action="calculate", reasoning="run calculator")

    assert dispatch(state) == "calculate"


def test_dispatch_routes_finish() -> None:
    state = _state()
    state["decision"] = PlannerDecision(action="finish", reasoning="done")

    assert dispatch(state) == "finish"


def test_decision_policy_calculator_applies_for_llm_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[PlannerDecision] = []
    replacement = PlannerDecision(action="calculate", reasoning="calculator gate")

    def fake_calculator(_state: State, decision: PlannerDecision) -> PlannerDecision:
        calls.append(decision)
        return replacement

    monkeypatch.setattr(planner_agent, "_apply_calculator_policy", fake_calculator)
    monkeypatch.setattr(planner_agent, "_emit_decision_event", lambda _decision: None)

    state = _state(iterations=2)
    state["decision"] = PlannerDecision(action="finish", reasoning="llm done")
    state["decision_origin"] = "llm"

    out = decision_policy_node(state)

    assert calls == [PlannerDecision(action="finish", reasoning="llm done")]
    assert out["decision"] is replacement


def test_decision_policy_calculator_skips_deterministic_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        planner_agent,
        "_apply_calculator_policy",
        lambda *_a, **_k: pytest.fail("calculator policy must not run"),
    )
    monkeypatch.setattr(planner_agent, "_emit_decision_event", lambda _decision: None)

    state = _state(iterations=2)
    decision = PlannerDecision(action="finish", reasoning="deterministic done")
    state["decision"] = decision
    state["decision_origin"] = "deterministic"

    out = decision_policy_node(state)

    assert out["decision"] is decision


def test_decision_policy_calculator_skips_llm_error_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        planner_agent,
        "_apply_calculator_policy",
        lambda *_a, **_k: pytest.fail("calculator policy must not run"),
    )
    monkeypatch.setattr(planner_agent, "_apply_retry_policy", lambda *_a, **_k: pytest.fail())
    monkeypatch.setattr(planner_agent, "_emit_decision_event", lambda _decision: None)

    state = _state(iterations=2)
    decision = PlannerDecision(action="finish", reasoning="Planner output invalid: scripted")
    state["decision"] = decision
    state["decision_origin"] = "llm_error"

    out = decision_policy_node(state)

    assert out["decision"] is decision


def test_decision_policy_llm_failed_removed() -> None:
    source = inspect.getsource(planner_agent)

    assert "llm_failed" not in source
    state = _state(iterations=2)
    state["decision"] = PlannerDecision(
        action="finish",
        reasoning="Planner output invalid: scripted",
    )
    state["decision_origin"] = "llm_error"
    out = decision_policy_node(state)

    decision = out["decision"]
    assert out.get("decision_origin") == "llm_error"
    assert decision is not None
    assert decision.action == "finish"


def test_decision_policy_writes_normalized_target_for_attempt_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_agent, "_emit_decision_event", lambda _decision: None)

    state = _state(iterations=2)
    state["decision"] = PlannerDecision(
        action="search",
        target_field="core.original",
        search_query="query",
    )
    state["decision_origin"] = "llm"

    out = decision_policy_node(state)
    source = inspect.getsource(planner_agent)

    assert out.get("normalized_target") == "core.original"
    assert 'attempt_target = state.get("normalized_target") or target' in source
    assert 'attempt_target=state.get("normalized_target") or target' in source
