"""Tests for conversation state validation helpers."""

from __future__ import annotations

import subprocess
import sys
import textwrap


def test_business_idea_from_reloaded_schema_validates_as_conversation_state() -> None:
    script = textwrap.dedent(
        """
        import importlib
        from datetime import date
        from uuid import uuid4

        import venturescope.planner.schema as planner_schema
        from venturescope.conversation.state import ConversationState

        reloaded_schema = importlib.reload(planner_schema)
        idea = reloaded_schema.BusinessIdea(
            description="FitTrack",
            location="whole world",
            currency="USD",
            today=date(2026, 5, 8),
        )

        state = ConversationState.model_validate(
            {"conversation_id": uuid4(), "business_idea": idea}
        )

        assert state.business_idea is not None
        assert state.business_idea.description == "FitTrack"
        assert state.business_idea.currency == "USD"
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
