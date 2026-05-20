from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest

from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.logging_decorator import LoggingLLMClient
from venturescope.llm.openai_client import OpenAIClient
from venturescope.planner import agent as planner_agent
from venturescope.planner.agent import (
    _capex_sanity,
    _currency_mismatch,
    _merge_evidence_into_state,
    acquisition_gate_node,
    calculate_node,
    decision_policy_node,
    plan_node,
    search_node,
)
from venturescope.planner.config import PlannerSettings, get_planner_settings
from venturescope.planner.schema import (
    Attempt,
    BusinessIdea,
    FieldEvidence,
    PlannerDecision,
    State,
)
from venturescope.planner.schema_adapter import empty_schema_for_profile, merge_evidence
from venturescope.schema.base import SourceType
from venturescope.schema.profiles import load_profile


@pytest.fixture(autouse=True)
def _reset_caches() -> Iterator[None]:
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()
    yield
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()


@pytest.fixture
def install_fake_llm(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    from venturescope import config as app_config

    def _install(client: FakeLLMClient) -> None:
        app_config.get_settings.cache_clear()
        monkeypatch.setenv("VENTURESCOPE_FAKE_LLM", "1")
        planner_agent._llm.cache_clear()
        monkeypatch.setattr(planner_agent, "_llm", lambda: client)

    yield _install
    app_config.get_settings.cache_clear()


def _idea(currency: str = "USD", capex_cap: float | None = None) -> BusinessIdea:
    return BusinessIdea(
        description="A subscription SaaS",
        location="USA",
        currency=currency,
        capex_budget_cap=capex_cap,
        today=date(2026, 5, 4),
    )


def _empty_state(idea: BusinessIdea | None = None) -> State:
    # Pre-populate sentinel decompositions for the subscription profile's
    # requires-components paths so plan_node's proactive-decomposition step
    # doesn't consume scripted FakeLLM responses meant for the planner itself.
    from venturescope.contracts.profiles import load_profile_spec

    profile_spec = load_profile_spec("subscription_recurring")
    # Sentinel decompositions are only meaningful for component-aggregating
    # modes (component_sum, percent_of_reference_plus_sum). Direct-mode entries
    # don't need a "main" component — adding one would route ask_user through
    # the component path and break tests that expect direct-aggregate handling.
    sentinel_decomps: dict[str, list[dict[str, Any]]] = {
        path: [{"key": "main", "label": path.split(".")[-1], "web_query": None}]
        for path, recipe in profile_spec.field_acquisition.items()
        if recipe.mode != "direct"
    }
    effective_idea = idea or _idea()
    schema = empty_schema_for_profile({"name": "subscription_recurring"})
    # Skip plan_node's initial region + currency confirmation gates for the bulk
    # of tests that aren't about those two confirmations.
    schema.setdefault("core", {})["currency"] = {
        "value": effective_idea.currency,
        "status": "FOUND",
        "source": "USER",
        "confidence": 1.0,
    }
    schema["core"]["region"] = {
        "value": effective_idea.location,
        "status": "FOUND",
        "source": "USER",
        "confidence": 1.0,
    }
    return State(
        idea=effective_idea,
        schema=schema,
        profile_name="subscription_recurring",
        terminology={},
        critical_parameters=[],
        static_field_acquisition={},
        dynamic_decompositions=sentinel_decomps,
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


def _state_with_profile(name: str = "subscription_recurring") -> State:
    profile = load_profile(name)
    state = _empty_state()
    schema = empty_schema_for_profile(profile)
    schema.setdefault("core", {})["currency"] = {
        "value": state["idea"].currency,
        "status": "FOUND",
        "source": "USER",
        "confidence": 1.0,
    }
    schema["core"]["region"] = {
        "value": state["idea"].location,
        "status": "FOUND",
        "source": "USER",
        "confidence": 1.0,
    }
    state["schema"] = schema
    state["profile_name"] = name
    state["terminology"] = dict(profile.get("terminology", {}))
    state["critical_parameters"] = list(profile.get("critical_parameters", []))
    # _empty_state already pre-populates sentinel decompositions for the
    # subscription_recurring requires-components paths.
    return state


def _filled_evidence(value: float, **kw: Any) -> FieldEvidence:
    return FieldEvidence(
        value=value,
        unit=kw.pop("unit", "USD/month"),
        source=kw.pop("source", SourceType.USER),
        confidence=kw.pop("confidence", "high"),
        **kw,
    )


def _iter_leaves(obj: Any, prefix: str = "") -> Iterator[tuple[str, dict[str, Any] | None]]:
    if isinstance(obj, dict) and "value" in obj and "status" in obj:
        yield prefix, obj
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_leaves(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_leaves(v, f"{prefix}[{i}]")


def test_plan_node_calculates_subscription_before_finish(install_fake_llm: Any) -> None:
    state = _empty_state()
    schema = state["schema"]
    for _path, leaf in list(_iter_leaves(schema)):
        if leaf is not None:
            leaf["value"] = 1.0
            leaf["status"] = "FOUND"
    state["schema"] = schema

    install_fake_llm(FakeLLMClient())

    out = decision_policy_node(acquisition_gate_node(state))
    decision = out["decision"]
    assert isinstance(decision, PlannerDecision)
    assert decision.action == "calculate"
    assert out["status"] == "running"


def test_calculate_node_records_blocked_result_for_missing_inputs() -> None:
    state = _empty_state()

    out = calculate_node(state)

    assert out["last_calculation_status"] == "BLOCKED"
    assert out["calculation_attempts"] == 1
    assert out["last_calculation_errors"]
    computed = out["schema"]["computed"]["subscription_recurring"]
    assert computed["status"] == "BLOCKED"
    assert computed["calculation_context"]["input_revision"] == state["schema"]["input_revision"]


def test_plan_node_search_cap_forces_ask_user(install_fake_llm: Any) -> None:
    state = _empty_state()
    target = "revenue_streams[0].price_per_unit"
    settings = get_planner_settings()
    state["attempts"][target] = [
        Attempt(
            iteration=i + 1,
            action="search",
            target_field=target,
            query_or_question=f"q-{i}",
            outcome="no_data",
        )
        for i in range(settings.max_attempts_per_field)
    ]

    fake_decision = PlannerDecision(
        action="search",
        target_field=target,
        search_query="another saas pricing query",
        reasoning="try once more",
    )
    install_fake_llm(FakeLLMClient(structured_responses=[fake_decision]))

    out = decision_policy_node(plan_node(state))
    decision = out["decision"]
    assert decision is not None
    assert decision.action == "ask_user"
    assert decision.target_field == target
    assert decision.user_question is not None
    assert "couldn't find reliable data" in decision.user_question.lower()


def test_plan_node_redirects_direct_ask_for_derived_field_to_component(
    install_fake_llm: Any,
) -> None:
    # When a dynamic decomposition already exists for a field, the planner
    # uses the recipe rather than the LLM's aggregate ask.
    state = _state_with_profile("subscription_recurring")
    target = "revenue_streams[0].variable_cost_per_unit"
    state["dynamic_decompositions"][target] = [
        {"key": "platform_fee", "label": "Platform fee", "web_query": "app store fee"},
        {"key": "servicing_cost", "label": "Servicing cost per subscriber", "web_query": None},
    ]
    aggregate_question = PlannerDecision(
        action="ask_user",
        target_field=target,
        user_question="What variable cost per subscriber should we assume?",
        reasoning="bad aggregate question",
    )
    install_fake_llm(FakeLLMClient(structured_responses=[aggregate_question]))

    out = decision_policy_node(plan_node(state))
    decision = out["decision"]
    assert decision is not None

    assert decision.action == "search"
    assert decision.target_field == target
    assert decision.target_component == "platform_fee"
    assert "variable cost per subscriber" not in (decision.user_question or "").lower()


def test_plan_node_after_blocked_search_fallback_asks_component_question() -> None:
    state = _state_with_profile("subscription_recurring")
    target = "revenue_streams[0].variable_cost_per_unit"
    state["dynamic_decompositions"][target] = [
        {"key": "platform_fee", "label": "Platform fee", "web_query": "app store fee"},
        {"key": "servicing_cost", "label": "Servicing cost per subscriber", "web_query": None},
    ]
    state["last_calculation_status"] = "BLOCKED"
    state["last_calculation_errors"] = [f"{target} requires components but source is USER"]
    state["attempts"][f"{target}#platform_fee"] = [
        Attempt(
            iteration=1,
            action="search",
            target_field=target,
            target_component="platform_fee",
            query_or_question="app store fee",
            outcome="no_data",
        )
    ]

    out = decision_policy_node(acquisition_gate_node(state))
    decision = out["decision"]
    assert decision is not None

    assert decision.action == "ask_user"
    assert decision.target_field == target
    assert decision.target_component == "platform_fee"
    assert decision.user_question is not None
    assert "platform" in decision.user_question.lower()
    assert "variable cost per subscriber" not in decision.user_question.lower()


def test_search_node_records_no_data_when_search_is_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ``search_field`` returns ``None`` evidence (technical failure),
    ``search_node`` records an ``outcome="no_data"`` attempt and routes
    back to plan via ``last_observation=None``."""
    from venturescope.search.schema import SearchTelemetry

    def _stub_search_field(**_kwargs: object) -> tuple[None, SearchTelemetry]:
        return None, SearchTelemetry(finish_reason="upstream_failure", error="stubbed")

    monkeypatch.setattr("venturescope.search.search_field", _stub_search_field)

    state = _state_with_profile("subscription_recurring")
    target = "revenue_streams[0].variable_cost_per_unit"
    state["iterations"] = 1
    state["decision"] = PlannerDecision(
        action="search",
        target_field=target,
        target_component="platform_fee_pct",
        search_query="app store subscription commission",
    )

    out = search_node(state)

    assert out["last_observation"] is None
    bucket = out["attempts"][f"{target}#platform_fee_pct"]
    assert bucket[-1].action == "search"
    assert bucket[-1].outcome == "no_data"
    assert bucket[-1].target_component == "platform_fee_pct"


def test_low_confidence_evidence_rejected_no_merge() -> None:
    state = _empty_state()
    target = "revenue_streams[0].price_per_unit"
    state["decision"] = PlannerDecision(
        action="search",
        target_field=target,
        search_query="saas pricing",
    )
    state["iterations"] = 1
    evidence = FieldEvidence(value=29.0, confidence="low", unit="USD/month")

    out = _merge_evidence_into_state(
        state, target, evidence, source_action="search", query_or_question="saas pricing"
    )

    assert "schema" not in out
    bucket = out["attempts"][target]
    assert bucket[-1].outcome == "low_confidence"
    assert bucket[-1].action == "search"


def test_merge_evidence_numeric_merge_into_revenue_stream() -> None:
    state = _empty_state()
    target = "revenue_streams[0].price_per_unit"
    state["decision"] = PlannerDecision(
        action="ask_user",
        target_field=target,
        user_question="What is your price per subscriber per month?",
    )
    state["iterations"] = 1
    evidence = _filled_evidence(49.0, unit="USD/month", source=SourceType.USER)

    out = _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="ask_user",
        query_or_question="What is your price per subscriber per month?",
        clear_user_answer=True,
    )

    new_schema = out["schema"]
    leaf = new_schema["revenue_streams"][0]["price_per_unit"]
    assert leaf["value"] == pytest.approx(49.0)
    assert leaf["unit"] == "USD/month"
    assert leaf["currency"] == "USD"
    assert leaf["status"] == "FOUND"
    assert out["last_user_answer"] is None
    assert out["attempts"][target][-1].outcome == "filled"


def test_merge_component_evidence_composes_subscription_variable_cost() -> None:
    state = _state_with_profile("subscription_recurring")
    variable_cost_target = "revenue_streams[0].variable_cost_per_unit"
    state["dynamic_decompositions"] = {
        variable_cost_target: [
            {"key": "platform_fee", "label": "Platform fee", "web_query": None},
            {"key": "payment_processing_fee", "label": "Payment processing fee", "web_query": None},
            {"key": "servicing_cost", "label": "Servicing cost per subscriber", "web_query": None},
        ]
    }
    state["iterations"] = 1

    for component, value in [
        ("platform_fee", 3.0),
        ("payment_processing_fee", 0.0),
        ("servicing_cost", 1.0),
    ]:
        out = _merge_evidence_into_state(
            state,
            variable_cost_target,
            _filled_evidence(value, unit="money/month", source=SourceType.USER),
            source_action="ask_user",
            query_or_question=f"question for {component}",
            target_component=component,
            clear_user_answer=True,
        )
        state["schema"] = out["schema"]
        state["attempts"] = out["attempts"]

    leaf = state["schema"]["revenue_streams"][0]["variable_cost_per_unit"]
    assert leaf["value"] == pytest.approx(4.0)
    assert leaf["unit"] == "money/month"
    assert leaf["source"] == "CALCULATED"
    assert leaf["status"] == "CALCULATED"
    assert [component["key"] for component in leaf["components"]] == [
        "platform_fee",
        "payment_processing_fee",
        "servicing_cost",
    ]


def test_merge_evidence_allows_zero_active_subscribers() -> None:
    state = _empty_state()
    target = "revenue_streams[0].units_per_month_initial"
    state["decision"] = PlannerDecision(
        action="ask_user",
        target_field=target,
        user_question="How many active subscribers do you expect to have at launch?",
    )
    state["iterations"] = 1
    evidence = _filled_evidence(0.0, unit="subscribers", source=SourceType.USER)

    out = _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="ask_user",
        query_or_question="How many active subscribers do you expect to have at launch?",
        clear_user_answer=True,
    )

    new_schema = out["schema"]
    leaf = new_schema["revenue_streams"][0]["units_per_month_initial"]
    assert leaf["value"] == pytest.approx(0.0)
    assert leaf["unit"] == "subscribers"
    assert leaf["status"] == "FOUND"
    assert out["last_user_answer"] is None
    assert out["attempts"][target][-1].outcome == "filled"


def test_merge_evidence_text_merge_into_core_region() -> None:
    state = _empty_state()
    target = "core.region"
    state["decision"] = PlannerDecision(
        action="ask_user",
        target_field=target,
        user_question="What city or neighborhood are you planning to operate in?",
    )
    state["iterations"] = 1
    evidence = FieldEvidence(
        value="Near Champs-Élysées, Paris",
        source=SourceType.USER,
        confidence="high",
        note="from user",
    )

    out = _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="ask_user",
        query_or_question="What city or neighborhood are you planning to operate in?",
        clear_user_answer=True,
    )

    new_schema = out["schema"]
    leaf = new_schema["core"]["region"]
    assert leaf["value"] == "Near Champs-Élysées, Paris"
    assert leaf["status"] == "FOUND"
    assert out["last_user_answer"] is None
    assert out["attempts"][target][-1].outcome == "filled"


def test_merge_evidence_uses_attempt_target_without_changing_schema_target() -> None:
    state = _empty_state()
    target = "revenue_streams[0].price_per_unit"
    attempt_target = "revenue_streams[0].price_per_unit.normalized"
    state["iterations"] = 1
    evidence = _filled_evidence(49.0, unit="USD/month", source=SourceType.USER)

    out = _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="ask_user",
        query_or_question="What is your price per subscriber per month?",
        clear_user_answer=True,
        attempt_target=attempt_target,
    )

    new_schema = out["schema"]
    leaf = new_schema["revenue_streams"][0]["price_per_unit"]
    assert leaf["value"] == pytest.approx(49.0)
    assert target not in out["attempts"]
    assert out["attempts"][attempt_target][-1].target_field == attempt_target
    assert out["attempts"][attempt_target][-1].outcome == "filled"


def test_currency_mismatch_rejects_foreign_marker() -> None:
    target = "core.opex_salaries_monthly"
    foreign = FieldEvidence(
        value=5000.0,
        unit="€/month",
        confidence="medium",
        note="from a German salary survey",
    )
    assert _currency_mismatch("USD", target, foreign) is True

    aligned = FieldEvidence(value=5000.0, unit="USD/month", confidence="medium")
    assert _currency_mismatch("USD", target, aligned) is False

    non_monetary = "customer_dynamics.monthly_churn_rate"
    assert _currency_mismatch("USD", non_monetary, foreign) is False


def test_capex_sanity_rejects_implausible_rent_vs_capex() -> None:
    idea = _idea(capex_cap=10_000)
    schema = empty_schema_for_profile({"name": "subscription_recurring"})
    schema["core"]["capex_initial"]["value"] = 1_000

    target = "core.opex_rent_utilities_monthly"
    bad = FieldEvidence(value=50_000, unit="USD/month", confidence="high")
    assert _capex_sanity(idea, schema, target, bad) is True

    ok = FieldEvidence(value=2_000, unit="USD/month", confidence="high")
    assert _capex_sanity(idea, schema, target, ok) is False

    other_target = "core.opex_salaries_monthly"
    assert _capex_sanity(idea, schema, other_target, bad) is False


def test_planner_settings_isolated_from_app_openai_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_OPENAI_MODEL", "gpt-totally-different")
    get_planner_settings.cache_clear()
    settings = get_planner_settings()
    assert isinstance(settings, PlannerSettings)
    assert settings.llm_model == "gpt-5.4"
    assert os.environ["VENTURESCOPE_OPENAI_MODEL"] == "gpt-totally-different"


def test_planner_llm_uses_planner_model_and_timeout_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from venturescope import config as app_config

    monkeypatch.delenv("VENTURESCOPE_FAKE_LLM", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "planner-test-key")
    monkeypatch.setenv("VENTURESCOPE_OPENAI_MODEL", "gpt-totally-different")
    monkeypatch.setenv("VENTURESCOPE_OPENAI_TIMEOUT_S", "5.0")
    app_config.get_settings.cache_clear()
    planner_agent._llm.cache_clear()

    client = planner_agent._llm()

    assert isinstance(client, LoggingLLMClient)
    inner = client._inner
    assert isinstance(inner, OpenAIClient)
    assert inner._model == "gpt-5.4"
    assert inner._timeout == 30.0

    app_config.get_settings.cache_clear()


def test_merge_evidence_is_idempotent_on_repeat() -> None:
    schema = empty_schema_for_profile({"name": "subscription_recurring"})
    target = "revenue_streams[0].price_per_unit"
    evidence = _filled_evidence(49.0, unit="USD/month")

    once = merge_evidence(schema, target, evidence)
    twice = merge_evidence(once, target, evidence)
    assert (
        once["revenue_streams"][0]["price_per_unit"]
        == twice["revenue_streams"][0]["price_per_unit"]
    )
