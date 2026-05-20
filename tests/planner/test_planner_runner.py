from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from typing import Any
from uuid import uuid4

import pytest

from venturescope.config import get_settings
from venturescope.conversation.checkpointer import (
    build_checkpointer,
    build_checkpointer_pool,
    setup_checkpointer,
)
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.planner import (
    PlannerStepResult,
    build_planner_graph,
    planner_thread_id,
    run_planner_step,
)
from venturescope.planner import agent as planner_agent
from venturescope.planner.config import get_planner_settings
from venturescope.planner.schema import BusinessIdea, FieldEvidence, PlannerDecision
from venturescope.schema.base import SourceType
from venturescope.schema.profiles import load_profile


@pytest.fixture(scope="module", autouse=True)
def _checkpointer_schema() -> Iterator[None]:
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    try:
        setup_checkpointer(pool, settings.langgraph_schema)
    finally:
        pool.close()  # type: ignore[attr-defined]
    yield


@pytest.fixture(autouse=True)
def _reset_planner_caches() -> Iterator[None]:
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


def _idea() -> BusinessIdea:
    return BusinessIdea(
        description="A subscription SaaS for design agencies",
        location="USA",
        currency="USD",
        target_audience="Small design agencies",
        capex_budget_cap=10_000.0,
        time_horizon_months=12,
        today=date(2026, 5, 4),
        business_tier="indie",
    )


def _profile(name: str = "subscription_recurring") -> dict[str, Any]:
    return load_profile(name)


def _ask_decision(target: str, question: str) -> PlannerDecision:
    return PlannerDecision(
        action="ask_user",
        target_field=target,
        user_question=question,
        reasoning="user-only field",
        suggested_answers=["sample answer"],
    )


def _evidence(value: float) -> FieldEvidence:
    return FieldEvidence(
        value=value,
        unit="USD/month",
        source=SourceType.USER,
        confidence="high",
        note="from user",
    )


def _build_graph_for(pool: Any) -> Any:
    checkpointer = build_checkpointer(pool)
    return build_planner_graph(checkpointer)


def _open_pool() -> Any:
    settings = get_settings()
    return build_checkpointer_pool(settings)


def _wipe_thread(pool: Any, thread_id: str) -> None:
    with pool.connection() as conn:
        for table in ("checkpoints", "checkpoint_writes", "checkpoint_blobs"):
            try:
                conn.execute(
                    f'DELETE FROM "{table}" WHERE thread_id = %s',
                    (thread_id,),
                )
            except Exception:
                pass


def test_run_planner_step_happy_path_returns_question(install_fake_llm: Any) -> None:
    target = "revenue_streams[0].price_per_unit"
    decision = _ask_decision(target, "What is your monthly subscription price?")
    install_fake_llm(FakeLLMClient(structured_responses=[decision]))

    pool = _open_pool()
    conversation_id = uuid4()
    thread_id = planner_thread_id(conversation_id)
    try:
        graph = _build_graph_for(pool)
        result = run_planner_step(
            graph,
            conversation_id=conversation_id,
            idea=_idea(),
            profile=_profile("generic"),
            prior_schema=None,
            user_message=None,
            previous_target_field=None,
        )

        assert isinstance(result, PlannerStepResult)
        assert result.finalized is False
        assert result.aborted is False
        assert result.target_field == target
        assert result.question_text == "What is your monthly subscription price?"
        assert result.suggested_answers == ["sample answer"]
        assert "revenue_streams" in result.new_schema
    finally:
        _wipe_thread(pool, thread_id)
        pool.close()


def test_restart_safety(install_fake_llm: Any) -> None:
    target = "revenue_streams[0].price_per_unit"

    fake = FakeLLMClient(
        structured_responses=[
            _ask_decision(target, "What is your monthly subscription price?"),
            _evidence(49.0),
            PlannerDecision(action="finish", reasoning="all collected"),
        ]
    )
    install_fake_llm(fake)

    conversation_id = uuid4()
    thread_id = planner_thread_id(conversation_id)

    pool1 = _open_pool()
    try:
        graph1 = _build_graph_for(pool1)
        first = run_planner_step(
            graph1,
            conversation_id=conversation_id,
            idea=_idea(),
            profile=_profile("generic"),
            prior_schema=None,
            user_message=None,
            previous_target_field=None,
        )
        assert first.target_field == target
        assert first.question_text is not None
        assert first.finalized is False
    finally:
        pool1.close()

    pool2 = _open_pool()
    try:
        graph2 = _build_graph_for(pool2)

        snapshot = graph2.get_state({"configurable": {"thread_id": thread_id}})
        assert snapshot is not None
        values = dict(snapshot.values)
        assert values.get("idea") is not None
        assert values.get("profile_name") == "generic"

        second = run_planner_step(
            graph2,
            conversation_id=conversation_id,
            idea=None,
            profile=None,
            prior_schema=first.new_schema,
            user_message="$49 per month",
            previous_target_field=target,
        )

        leaf = second.new_schema["revenue_streams"][0]["price_per_unit"]
        assert leaf["value"] == pytest.approx(49.0)
        assert leaf["status"] == "FOUND"
        assert second.soft_extraction_retry is False
    finally:
        _wipe_thread(pool2, thread_id)
        pool2.close()


def test_run_planner_step_finalizes_when_planner_decides_finish(
    install_fake_llm: Any,
) -> None:
    target = "revenue_streams[0].price_per_unit"

    fake = FakeLLMClient(
        structured_responses=[
            _ask_decision(target, "Price per subscriber per month?"),
            _evidence(99.0),
            PlannerDecision(action="finish", reasoning="all collected"),
        ]
    )
    install_fake_llm(fake)

    conversation_id = uuid4()
    thread_id = planner_thread_id(conversation_id)
    pool = _open_pool()
    try:
        graph = _build_graph_for(pool)

        first = run_planner_step(
            graph,
            conversation_id=conversation_id,
            idea=_idea(),
            profile=_profile("generic"),
            prior_schema=None,
            user_message=None,
            previous_target_field=None,
        )
        assert first.target_field == target
        assert first.finalized is False

        second = run_planner_step(
            graph,
            conversation_id=conversation_id,
            idea=None,
            profile=None,
            prior_schema=first.new_schema,
            user_message="99 USD/month",
            previous_target_field=target,
        )

        assert second.finalized is True
        assert second.aborted is False
        assert second.question_text is None
        leaf = second.new_schema["revenue_streams"][0]["price_per_unit"]
        assert leaf["value"] == pytest.approx(99.0)
    finally:
        _wipe_thread(pool, thread_id)
        pool.close()
