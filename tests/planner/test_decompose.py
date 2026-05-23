"""Minimal tests for parent source_preference inheritance and lazy decomposition."""

from __future__ import annotations

from datetime import date
from typing import Any

import venturescope.planner.agent as agent_module
from venturescope.contracts.parameters import SourceType
from venturescope.contracts.profiles import (
    AcquisitionComponent,
    FieldAcquisition,
)
from venturescope.planner.agent import _proactive_decompositions
from venturescope.planner.decompose import build_dynamic_recipes
from venturescope.planner.schema import BusinessIdea


def _idea() -> BusinessIdea:
    return BusinessIdea(
        description="A subscription app",
        location="USA",
        currency="USD",
        today=date(2026, 5, 4),
    )


def test_parent_source_preference_wins_when_component_unset() -> None:
    """Component without its own source_preference inherits the parent's."""
    parent = FieldAcquisition(
        mode="component_sum",
        components=[
            AcquisitionComponent(key="a", label="A", source_preference=None),
            AcquisitionComponent(
                key="b",
                label="B",
                source_preference=[SourceType.WEB, SourceType.USER],
            ),
        ],
        source_preference=[SourceType.USER],
    )
    a, b = parent.components
    # 'a' has no own preference → inherits parent's [USER]
    assert parent.effective_source_preference(a) == [SourceType.USER]
    # 'b' has explicit preference → keeps its own
    assert parent.effective_source_preference(b) == [SourceType.WEB, SourceType.USER]


def test_build_dynamic_recipes_propagates_static_parent_metadata() -> None:
    """Static profile metadata (mode/output_unit/source_preference) flows from
    JSON-style parent into the dynamic recipe."""
    static_fa = {
        "revenue_streams[0].variable_cost_per_unit": {
            "mode": "component_sum",
            "output_unit": "money/subscriber/month",
            "source_preference": ["WEB", "USER"],
        }
    }
    specs: dict[str, list[dict[str, Any]]] = {
        "revenue_streams[0].variable_cost_per_unit": [
            {"key": "platform_fee", "label": "Platform fee", "web_query": "fee"},
            {"key": "processing_fee", "label": "Processing", "web_query": None},
        ]
    }
    recipes = build_dynamic_recipes(specs, static_fa)
    recipe = recipes["revenue_streams[0].variable_cost_per_unit"]
    assert recipe.mode == "component_sum"
    assert recipe.output_unit == "money/subscriber/month"
    assert recipe.source_preference == [SourceType.WEB, SourceType.USER]
    # Components inherit parent preference (their own is None).
    for component in recipe.components:
        assert component.source_preference is None
        assert recipe.effective_source_preference(component) == [
            SourceType.WEB,
            SourceType.USER,
        ]


def test_decomposition_plan_accepts_empty_components() -> None:
    """ADR-0006 §D: LLM может ответить пустым списком — это валидный ответ
    «декомпозиция не нужна»."""
    from venturescope.planner.decompose import _DecompositionPlan

    plan = _DecompositionPlan.model_validate({"components": []})
    assert plan.components == []


def test_build_dynamic_recipes_skips_empty_specs() -> None:
    """Пустой specs → recipe не создаётся, поле падает в direct."""
    static_fa = {
        "core.capex_initial": {
            "mode": "component_sum",
            "output_unit": "money",
            "source_preference": ["WEB"],
        }
    }
    recipes = build_dynamic_recipes({"core.capex_initial": []}, static_fa)
    assert recipes == {}


def test_proactive_decompositions_is_lazy_one_llm_call_per_tick(
    monkeypatch: Any,
) -> None:
    """Even if multiple paths need fresh decomposition, only the first one is
    sent to the LLM per call. The next plan tick handles the next path."""
    static_fa = {
        "core.opex_salaries_monthly": {
            "mode": "component_sum",
            "output_unit": "money/month",
            "source_preference": ["USER"],
        },
        "core.opex_marketing_monthly": {
            "mode": "component_sum",
            "output_unit": "money/month",
            "source_preference": ["USER"],
        },
        "core.capex_initial": {
            "mode": "component_sum",
            "output_unit": "money",
            "source_preference": ["WEB", "USER"],
        },
    }

    call_log: list[str] = []

    def fake_generate(
        path: str,
        _idea: Any,
        _llm: Any,
        *,
        output_unit: str | None = None,
    ) -> list[dict[str, Any]]:
        call_log.append(path)
        return [
            {"key": "a", "label": "Component A", "web_query": None},
            {"key": "b", "label": "Component B", "web_query": None},
        ]

    monkeypatch.setattr(agent_module, "generate_decomposition", fake_generate)

    schema_dict: dict[str, Any] = {"core": {}}
    updated = _proactive_decompositions(static_fa, schema_dict, {}, _idea())

    # Lazy: exactly one LLM call even though three paths needed decomposition.
    assert len(call_log) == 1
    # Only the first-iterated path gets stored.
    assert set(updated.keys()) == {call_log[0]}
