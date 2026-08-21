"""Минимальный smoke для tool-loop советника по рычагам (см. docs/lever-advisor)."""

from __future__ import annotations

import json

from test_subscription_recurring_calculator import _document

from venturescope.lever_advisor import LeverAnalysisStatus, analyze_levers
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.tools import ToolCall, ToolTurnResult

_PM = 24


def _turn(tool_name: str, args: dict, *, call_id: str = "c1") -> ToolTurnResult:
    return ToolTurnResult(
        text="",
        tool_calls=[ToolCall(id=call_id, name=tool_name, arguments=json.dumps(args))],
        assistant_message={"role": "assistant"},
    )


def test_analyze_levers_happy_path_uses_authoritative_numbers() -> None:
    # Скрипт: агент гоняет goal_seek по CAC, затем finish с одной рекомендацией.
    fake = FakeLLMClient(
        tool_turn_responses=[
            _turn(
                "goal_seek",
                {
                    "lever_path": "customer_dynamics.acquisition_cost_per_customer",
                    "metric": "ltv_to_cac_ratio",
                    "target_value": 12.0,
                },
            ),
            _turn(
                "finish",
                {
                    "status": "ok",
                    "metric": "ltv_to_cac_ratio",
                    "direction": "at_least",
                    "target_value": 12.0,
                    "restated_goal": "LTV:CAC at least 12",
                    "verdict": "Lower CAC to hit the unit-economics target.",
                    "recommendations": [
                        {
                            "lever_path": "customer_dynamics.acquisition_cost_per_customer",
                            "rationale": "Acquisition cost is the binding constraint here.",
                        }
                    ],
                },
                call_id="c2",
            ),
        ]
    )

    analysis = analyze_levers(
        _document(), "I want LTV:CAC of at least 12", projection_months=_PM, llm=fake
    )

    assert analysis.status is LeverAnalysisStatus.OK
    assert len(analysis.recommendations) == 1
    rec = analysis.recommendations[0]
    assert rec.reached
    # Число — из детерминированного goal_seek (≈66.67), не из текста LLM.
    assert rec.target_value is not None
    assert abs(rec.target_value - 66.6667) < 0.5


def test_analyze_levers_unsupported_goal() -> None:
    fake = FakeLLMClient(
        tool_turn_responses=[
            _turn(
                "finish",
                {
                    "status": "unsupported_goal",
                    "restated_goal": "",
                    "verdict": "This goal is not about a supported metric.",
                    "recommendations": [],
                    "message": "Brand awareness is not modeled by the calculator.",
                },
            )
        ]
    )

    analysis = analyze_levers(
        _document(), "make my brand more famous", projection_months=_PM, llm=fake
    )

    assert analysis.status is LeverAnalysisStatus.UNSUPPORTED_GOAL
    assert analysis.recommendations == []
    assert analysis.target is None
