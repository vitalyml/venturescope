"""Tests for the search_field agent loop.

The agent runs against scripted ToolTurnResult responses (via
FakeLLMClient) and a monkey-patched ``execute_sub_search`` so the tests
exercise loop control flow, telemetry accounting, and failure-mode
plumbing without touching the network or live LLMs.

The map-reduce sub-search itself is exercised by tests that monkey-patch
its own dependencies (lightpanda, weak LLM) — out of scope here.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest

from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.tools import ToolCall, ToolTurnResult
from venturescope.planner.schema import BusinessIdea, FieldEvidence
from venturescope.search import search_field
from venturescope.search.agent import (
    _build_formula_from_finish_args,
    _execute_finish,
    _finish_to_evidence,
    _prefix_note_with_broadening_badge,
    _validate_finish_reflection,
)
from venturescope.search.config import SearchSettings


def _scripted_turn(tool_calls: list[ToolCall]) -> ToolTurnResult:
    """Build a minimal ToolTurnResult.

    The agent code reads ``turn.tool_calls`` and appends
    ``turn.assistant_message`` to the running message list. The fake
    LLM does not inspect either, so the assistant_message can be a
    placeholder dict.
    """
    return ToolTurnResult(
        text="",
        tool_calls=tool_calls,
        assistant_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in tool_calls
            ],
        },
    )


def _tc(call_id: str, name: str, **args: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=json.dumps(args))


class _DummyAdk:
    """Stub for GoogleAdkSearch used when sub-search is monkey-patched.

    ``grounded_search`` should never be invoked in tests that patch
    ``execute_sub_search``. Calling it explodes so we catch unintended
    pathway leaks.
    """

    def grounded_search(self, query: str, *, location: str | None = None) -> Any:
        raise AssertionError(
            f"unexpected ADK call (query={query!r}); did execute_sub_search patch fail?"
        )


@pytest.fixture
def settings_no_cache_no_retries() -> SearchSettings:
    return SearchSettings(enable_cache=False, max_transient_retries=0)


class TestHappyPath:
    def test_single_search_then_finish(
        self,
        idea: BusinessIdea,
        settings_no_cache_no_retries: SearchSettings,
    ) -> None:
        turns = [
            _scripted_turn(
                [
                    _tc(
                        "c1",
                        "search_sub_metric",
                        query="monthly rent for cafe in central London",
                        measurement_spec="GBP/month, rent + utilities",
                    )
                ]
            ),
            _scripted_turn(
                [
                    _tc(
                        "f1",
                        "finish",
                        value=4500.0,
                        unit="GBP/month",
                        confidence="medium",
                        note="from RICS commercial rent data",
                        broadening_attempted=False,
                        applies_to_target_scope="exact",
                    )
                ]
            ),
        ]
        strong = FakeLLMClient(tool_turn_responses=turns)
        sub_evidence = FieldEvidence(
            value=4500.0,
            unit="GBP/month",
            confidence="medium",
            note="rent estimate from primary source",
        )

        with patch(
            "venturescope.search.agent.execute_sub_search",
            return_value=(sub_evidence, {"cache_hit": False, "n_kept": 2}),
        ):
            evidence, telem = search_field(
                target_field="core.opex_rent_utilities_monthly",
                idea=idea,
                settings=settings_no_cache_no_retries,
                adk=_DummyAdk(),  # type: ignore[arg-type]
                strong_llm=strong,
                weak_llm=strong,
                session_factory=None,
            )

        assert evidence is not None
        assert evidence.value == 4500.0
        assert evidence.unit == "GBP/month"
        assert evidence.confidence == "medium"
        assert telem.finish_reason == "finish"
        assert telem.n_tool_calls == 2
        assert telem.n_searches == 1
        assert telem.n_searches_cached == 0
        assert telem.error is None


class TestBudgetExhaustion:
    def test_returns_none_when_finish_never_called(
        self,
        idea: BusinessIdea,
        settings_no_cache_no_retries: SearchSettings,
    ) -> None:
        # Force tight budget = 2; queue 10 search-only turns. Loop should
        # break after 2 tool calls without ever calling finish.
        settings = settings_no_cache_no_retries.model_copy(update={"max_tool_calls": 2})
        turns = [
            _scripted_turn([_tc(f"c{i}", "search_sub_metric", query=f"q{i}", measurement_spec="")])
            for i in range(10)
        ]
        strong = FakeLLMClient(tool_turn_responses=turns)
        sub_evidence = FieldEvidence(value=1.0, unit="x", confidence="low", note="ok")

        with patch(
            "venturescope.search.agent.execute_sub_search",
            return_value=(sub_evidence, {"cache_hit": False}),
        ):
            evidence, telem = search_field(
                target_field="core.team_size",
                idea=idea,
                settings=settings,
                adk=_DummyAdk(),  # type: ignore[arg-type]
                strong_llm=strong,
                weak_llm=strong,
                session_factory=None,
            )

        assert evidence is None
        assert telem.finish_reason == "budget_exhausted"
        assert telem.n_tool_calls == 2


class TestSemanticNoData:
    def test_finish_with_null_value_returns_evidence_not_none(
        self,
        idea: BusinessIdea,
        settings_no_cache_no_retries: SearchSettings,
    ) -> None:
        # Case D in the design doc: agent CALLED finish with value=null.
        # We still return a FieldEvidence (with value=None, confidence=low),
        # not None. This is the signal "looked, no data — ask the user".
        turns = [
            _scripted_turn(
                [_tc("c1", "search_sub_metric", query="obscure stat", measurement_spec="")]
            ),
            _scripted_turn(
                [
                    _tc(
                        "f1",
                        "finish",
                        value=None,
                        unit="USD/month",
                        confidence="low",
                        note="no usable sources found",
                        broadening_attempted=False,
                        applies_to_target_scope="exact",
                    )
                ]
            ),
        ]
        strong = FakeLLMClient(tool_turn_responses=turns)
        sub_evidence = FieldEvidence(value=None, confidence="low", note="map step found nothing")

        with patch(
            "venturescope.search.agent.execute_sub_search",
            return_value=(sub_evidence, {"cache_hit": False}),
        ):
            evidence, telem = search_field(
                target_field="core.opex_other_monthly",
                idea=idea,
                settings=settings_no_cache_no_retries,
                adk=_DummyAdk(),  # type: ignore[arg-type]
                strong_llm=strong,
                weak_llm=strong,
                session_factory=None,
            )

        assert evidence is not None
        assert evidence.value is None
        assert evidence.confidence == "low"
        assert telem.finish_reason == "finish"
        assert telem.error is None


class TestUpstreamFailure:
    def test_returns_none_when_strong_llm_raises(
        self,
        idea: BusinessIdea,
        settings_no_cache_no_retries: SearchSettings,
    ) -> None:
        # FakeLLMClient with an empty queue raises LLMInvalidOutputError
        # on the first complete_with_tools call. The agent catches it and
        # records an upstream_failure.
        strong = FakeLLMClient(tool_turn_responses=[])

        evidence, telem = search_field(
            target_field="core.team_size",
            idea=idea,
            settings=settings_no_cache_no_retries,
            adk=_DummyAdk(),  # type: ignore[arg-type]
            strong_llm=strong,
            weak_llm=strong,
            session_factory=None,
        )

        assert evidence is None
        assert telem.finish_reason == "upstream_failure"
        assert telem.error is not None


class TestParallelSearchesInOneTurn:
    def test_two_searches_one_turn(
        self,
        idea: BusinessIdea,
        settings_no_cache_no_retries: SearchSettings,
    ) -> None:
        # Single agent turn issues TWO search calls — the loop should
        # execute them concurrently (ThreadPoolExecutor) and count both.
        turns = [
            _scripted_turn(
                [
                    _tc("c1", "search_sub_metric", query="adspend", measurement_spec=""),
                    _tc(
                        "c2",
                        "search_sub_metric",
                        query="conversion rate",
                        measurement_spec="",
                    ),
                ]
            ),
            _scripted_turn(
                [_tc("p1", "compute", formula="a / b", variables={"a": 10000.0, "b": 50.0})]
            ),
            _scripted_turn(
                [
                    _tc(
                        "f1",
                        "finish",
                        value=200.0,
                        unit="USD/customer",
                        confidence="medium",
                        note="CAC from adspend / paid customers",
                        broadening_attempted=False,
                        applies_to_target_scope="exact",
                    )
                ]
            ),
        ]
        strong = FakeLLMClient(tool_turn_responses=turns)
        # Compute uses a=10000 and b=50. The runtime validator requires each
        # variable to match a prior search_sub_metric result, so the two mocked
        # searches return distinct values that ground both variables.
        sub_evidences: list[tuple[FieldEvidence, dict[str, Any]]] = [
            (FieldEvidence(value=10000.0, unit="USD", confidence="medium", note="ok"), {}),
            (FieldEvidence(value=50.0, unit="customers", confidence="medium", note="ok"), {}),
        ]

        with patch(
            "venturescope.search.agent.execute_sub_search",
            side_effect=sub_evidences,
        ):
            evidence, telem = search_field(
                target_field="customer_dynamics.acquisition_cost_per_customer",
                idea=idea,
                settings=settings_no_cache_no_retries,
                adk=_DummyAdk(),  # type: ignore[arg-type]
                strong_llm=strong,
                weak_llm=strong,
                session_factory=None,
            )

        assert evidence is not None
        assert evidence.value == 200.0
        assert telem.n_searches == 2
        assert telem.n_compute == 1
        assert telem.n_tool_calls == 4  # 2 searches + 1 compute + 1 finish
        assert telem.n_agent_turns == 3


class TestComputeToolRejectsBadFormula:
    def test_invalid_formula_surfaced_as_tool_error(
        self,
        idea: BusinessIdea,
        settings_no_cache_no_retries: SearchSettings,
    ) -> None:
        # Agent emits a malformed compute call. The error should arrive
        # at the LLM as a tool result (so the next turn can retry), and
        # the loop should continue.
        turns = [
            _scripted_turn(
                [
                    _tc(
                        "p1",
                        "compute",
                        formula="a + b; c",  # semicolon — rejected
                        variables={"a": 1, "b": 2, "c": 3},
                    )
                ]
            ),
            _scripted_turn(
                [
                    _tc(
                        "f1",
                        "finish",
                        value=None,
                        unit="x",
                        confidence="low",
                        note="compute failed, no fallback",
                        broadening_attempted=False,
                        applies_to_target_scope="exact",
                    )
                ]
            ),
        ]
        strong = FakeLLMClient(tool_turn_responses=turns)

        evidence, telem = search_field(
            target_field="core.team_size",
            idea=idea,
            settings=settings_no_cache_no_retries,
            adk=_DummyAdk(),  # type: ignore[arg-type]
            strong_llm=strong,
            weak_llm=strong,
            session_factory=None,
        )

        assert evidence is not None
        assert evidence.value is None
        # n_compute counts SUCCESSFUL computes only; a rejected formula
        # surfaces as a tool-error result to the LLM but does not bump
        # the counter. The tool_call slot, however, was consumed.
        assert telem.n_compute == 0
        assert telem.n_tool_calls == 2  # the bad compute + the finish
        assert telem.finish_reason == "finish"


# ─── ADR-0006 §E: formula echoed in finish ────────────────────────────────────


def test_build_formula_from_finish_args_none_when_no_formula() -> None:
    assert _build_formula_from_finish_args({"value": 5.0}) is None
    assert _build_formula_from_finish_args({"formula": None}) is None
    assert _build_formula_from_finish_args({"formula": ""}) is None


def test_build_formula_from_finish_args_wraps_compute_payload() -> None:
    formula = _build_formula_from_finish_args(
        {
            "formula": "area * price_per_sqm",
            "variables": [
                {"name": "area", "value": 80, "unit": "m^2", "source_url": "https://a.com"},
                {
                    "name": "price_per_sqm",
                    "value": 25.0,
                    "unit": "EUR/m^2/month",
                    "confidence": "medium",
                    "note": "office grade B",
                },
            ],
        }
    )
    assert formula is not None
    assert formula.expression == "area * price_per_sqm"
    assert [c.label for c in formula.components] == ["area", "price_per_sqm"]
    assert formula.components[0].source_refs == ["https://a.com"]
    assert formula.components[1].note == "office grade B"


def test_finish_to_evidence_attaches_formula() -> None:
    evidence = _finish_to_evidence(
        {
            "value": 2000.0,
            "unit": "EUR/month",
            "confidence": "medium",
            "note": "area × price/m²",
            "formula": "area * price_per_sqm",
            "variables": [
                {"name": "area", "value": 80},
                {"name": "price_per_sqm", "value": 25.0},
            ],
        },
        observations=[],
    )
    assert evidence.formula is not None
    assert evidence.formula.expression == "area * price_per_sqm"
    assert evidence.value == 2000.0


def test_finish_to_evidence_no_formula_when_compute_unused() -> None:
    evidence = _finish_to_evidence(
        {"value": 5.0, "unit": "people", "confidence": "high", "note": "team"},
        observations=[],
    )
    assert evidence.formula is None


# ─── PROGRESSIVE BROADENING reflection (finish validator) ─────────────────────


def test_finish_validator_accepts_exact_when_not_broadened() -> None:
    errors = _validate_finish_reflection(
        {
            "value": 9.0,
            "unit": "EUR/month",
            "confidence": "high",
            "note": "single primary source",
            "broadening_attempted": False,
            "applies_to_target_scope": "exact",
        }
    )
    assert errors == []


def test_finish_validator_accepts_broadened_with_full_reflection() -> None:
    errors = _validate_finish_reflection(
        {
            "value": 12.0,
            "unit": "EUR",
            "confidence": "medium",
            "note": "from subscription mobile app benchmark",
            "broadening_attempted": True,
            "original_query": "meditation app CAC indie Berlin",
            "broadening_dropped": "industry",
            "applies_to_target_scope": "broader_category",
        }
    )
    assert errors == []


def test_finish_validator_rejects_broadened_with_high_confidence() -> None:
    errors = _validate_finish_reflection(
        {
            "value": 12.0,
            "unit": "EUR",
            "confidence": "high",
            "note": "x",
            "broadening_attempted": True,
            "original_query": "x",
            "broadening_dropped": "industry",
            "applies_to_target_scope": "broader_category",
        }
    )
    assert any("cap confidence" in e for e in errors)


def test_finish_validator_rejects_broadened_missing_dropped_qualifier() -> None:
    errors = _validate_finish_reflection(
        {
            "value": 12.0,
            "unit": "EUR",
            "confidence": "medium",
            "note": "x",
            "broadening_attempted": True,
            "original_query": "x",
            "applies_to_target_scope": "broader_category",
        }
    )
    assert any("broadening_dropped" in e for e in errors)


def test_finish_validator_rejects_broadened_with_exact_scope() -> None:
    errors = _validate_finish_reflection(
        {
            "broadening_attempted": True,
            "original_query": "x",
            "broadening_dropped": "tier",
            "confidence": "medium",
            "applies_to_target_scope": "exact",
        }
    )
    assert any("exact" in e and "broader_category" in e for e in errors)


def test_finish_validator_rejects_non_broadened_with_broader_scope() -> None:
    errors = _validate_finish_reflection(
        {
            "broadening_attempted": False,
            "applies_to_target_scope": "broader_category",
        }
    )
    assert any("broader_category" in e for e in errors)


def test_finish_validator_rejects_bad_scope_value() -> None:
    errors = _validate_finish_reflection(
        {"broadening_attempted": False, "applies_to_target_scope": "nonsense"}
    )
    assert any("applies_to_target_scope" in e for e in errors)


def test_execute_finish_returns_error_observation_on_invalid_reflection() -> None:
    obs = _execute_finish(
        {
            "value": 12.0,
            "unit": "EUR",
            "confidence": "high",  # invalid with broadening
            "note": "x",
            "broadening_attempted": True,
            "original_query": "x",
            "broadening_dropped": "industry",
            "applies_to_target_scope": "broader_category",
        }
    )
    assert "error" in obs
    assert "fix_hint" in obs


def test_execute_finish_passes_through_when_valid() -> None:
    args = {
        "value": 9.0,
        "unit": "EUR/month",
        "confidence": "high",
        "note": "single primary",
        "broadening_attempted": False,
        "applies_to_target_scope": "exact",
    }
    obs = _execute_finish(args)
    assert "error" not in obs
    assert obs["value"] == 9.0


def test_prefix_note_badge_when_broadened() -> None:
    note = _prefix_note_with_broadening_badge(
        {
            "note": "from subscription mobile app benchmark",
            "broadening_attempted": True,
            "broadening_dropped": "industry",
            "original_query": "meditation app CAC indie Berlin",
        }
    )
    assert note is not None
    assert note.startswith(
        "[broader-category · dropped=industry · from «meditation app CAC indie Berlin»]"
    )
    assert "subscription mobile app benchmark" in note


def test_prefix_note_unchanged_when_no_broadening() -> None:
    note = _prefix_note_with_broadening_badge(
        {"note": "exact match from primary source", "broadening_attempted": False}
    )
    assert note == "exact match from primary source"
