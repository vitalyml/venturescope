"""Regression suite for the search subagent against the 20 golden eval cases.

These tests are LIVE — they hit ADK and OpenAI for real. They are gated
by ``VENTURESCOPE_RUN_SEARCH_EVAL=1`` and marked ``slow``, so ``make test``
skips them. Run manually:

    VENTURESCOPE_RUN_SEARCH_EVAL=1 poetry run pytest tests/search/test_eval_regression.py -v

Eval cases live in the notebook
(``notebooks/metrics/planner_search/eval_cases.py``) and are imported via
``sys.path`` insertion so the notebook stays the single source of truth.
Acceptance gate: per-case pass rate ≥ the baseline recorded in the MR
description (engineer pastes the number from the prior notebook run).
"""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

_EVAL_DIR = Path(__file__).resolve().parents[2] / "notebooks" / "metrics" / "planner_search"


_should_run = os.getenv("VENTURESCOPE_RUN_SEARCH_EVAL") == "1"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not _should_run,
        reason="set VENTURESCOPE_RUN_SEARCH_EVAL=1 to run live eval against ADK + OpenAI",
    ),
]


def _load_eval_cases() -> list[Any]:
    """Import EVAL_CASES from the notebook directory via sys.path."""
    if str(_EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(_EVAL_DIR))
    from eval_cases import EVAL_CASES  # type: ignore[import-not-found]

    return list(EVAL_CASES)


def _case_id(case: Any) -> str:
    return f"{case.profile}::{case.id}"


@pytest.mark.parametrize("case", _load_eval_cases() if _should_run else [], ids=_case_id)
def test_search_field_in_golden_range(case: Any) -> None:
    """One regression case: run search_field, assert value in golden range."""
    from venturescope.planner.schema import BusinessIdea
    from venturescope.search import search_field

    idea = BusinessIdea(
        description=case.idea,
        location=case.location,
        currency=case.idea_currency,
        today=date.today(),
    )
    evidence, telem = search_field(
        target_field=case.target_field,
        idea=idea,
        measurement_spec=case.metric_definition,
    )

    assert evidence is not None, (
        f"case {case.id} returned None evidence (technical failure: "
        f"{telem.error or telem.finish_reason})"
    )

    if evidence.value is None:
        pytest.fail(
            f"case {case.id}: agent searched but found no data. "
            f"Golden range was [{case.preferred_range_low}, {case.preferred_range_high}] "
            f"{case.unit}. Note: {evidence.note}"
        )

    value = float(evidence.value)
    assert case.preferred_range_low <= value <= case.preferred_range_high, (
        f"case {case.id}: value={value} {evidence.unit} outside "
        f"[{case.preferred_range_low}, {case.preferred_range_high}] {case.unit}. "
        f"Confidence: {evidence.confidence}. Note: {evidence.note}"
    )
