"""Unit tests for venturescope.planner.prompts.

Focus on the contract of ``planner_prompt`` — what it renders into the system
and user messages, particularly the ADR-0005 additions (composite-fields block,
canonical glossary, target_component requirement).
"""

from __future__ import annotations

from datetime import date

from venturescope.planner.prompts import planner_prompt
from venturescope.planner.schema import BusinessIdea


def _idea() -> BusinessIdea:
    return BusinessIdea(
        description="office coffee subscription",
        location="Serbia",
        currency="EUR",
        constraints=[],
        today=date(2026, 5, 12),
        language="en",
    )


def test_planner_prompt_renders_composite_fields_block() -> None:
    """ADR-0005: composite (W-comp) fields appear as a dedicated block in the
    user message and the system message references target_component."""
    composite = [
        "revenue_streams[0].variable_cost_per_unit",
        "core.opex_marketing_monthly",
        "core.opex_other_monthly",
        "core.capex_initial",
    ]
    system, user = planner_prompt(
        idea=_idea(),
        schema_dict={},
        attempts={},
        notes=[],
        iterations=1,
        max_iters=10,
        field_sources={"core.capex_initial": "either"},
        missing=["core.capex_initial"],
        composite_fields=composite,
    )

    # System prompt teaches the W-comp rule and the glossary.
    assert "target_component" in system
    assert "Composite fields" in system or "composite fields" in system.lower()
    assert "Canonical financial glossary" in system
    assert "CAC" in system
    assert "FORBIDDEN" in system

    # User message lists each composite field.
    assert "Composite fields" in user
    for path in composite:
        assert path in user


def test_planner_prompt_handles_no_composite_fields() -> None:
    """When the profile has no composite fields, render a friendly default."""
    system, user = planner_prompt(
        idea=_idea(),
        schema_dict={},
        attempts={},
        notes=[],
        iterations=1,
        max_iters=10,
        field_sources={},
        missing=[],
        composite_fields=[],
    )
    assert "none — every field accepts a direct aggregate value" in user
    # Glossary still rendered even when no composite fields for this profile.
    assert "Canonical financial glossary" in system
