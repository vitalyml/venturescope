"""Standalone driver for the planner subgraph.

Usage:
    poetry run python scripts/run_planner.py
    VENTURESCOPE_FAKE_LLM=1 poetry run python scripts/run_planner.py

Skips the router; feeds a hand-crafted BusinessIdea and a profile straight
into the planner. Uses an in-memory checkpointer, so no Postgres is needed.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import date
from uuid import uuid4

from venturescope.planner import (
    BusinessIdea,
    PlannerStepResult,
    compile_graph,
    run_planner_step,
)
from venturescope.schema.profiles import load_profile

DEFAULT_PROFILE = "subscription_recurring"


def _print_step(step: PlannerStepResult) -> None:
    print("\n--- planner step ---")
    print(f"  target_field   = {step.target_field}")
    print(f"  finalized      = {step.finalized}")
    print(f"  aborted        = {step.aborted}")
    print(f"  question_text  = {step.question_text!r}")
    if step.suggested_answers:
        print(f"  suggested      = {step.suggested_answers}")


def main() -> int:
    logging.basicConfig(
        level=os.getenv("PLANNER_LOG_LEVEL", "INFO").upper(),
        format="%(levelname)s %(name)s | %(message)s",
        stream=sys.stderr,
    )
    graph = compile_graph()
    conv_id = uuid4()

    idea = BusinessIdea(
        description="A subscription SaaS for design agencies",
        location="USA",
        currency="USD",
        target_audience="Small design agencies",
        capex_budget_cap=10_000.0,
        time_horizon_months=12,
        today=date.today(),
    )
    profile = load_profile(DEFAULT_PROFILE)

    print(f"thread_id (conv): {conv_id}")
    print(f"profile:          {DEFAULT_PROFILE}")
    print(f"idea:             {idea.description}")

    step = run_planner_step(
        graph,
        conversation_id=conv_id,
        idea=idea,
        profile=profile,
        prior_schema=None,
        user_message=None,
        previous_target_field=None,
    )
    _print_step(step)

    prev_target = step.target_field
    while not step.finalized and not step.aborted:
        if not step.question_text:
            print("planner did not finalize and did not ask — aborting", file=sys.stderr)
            return 2
        try:
            answer = input("\nyour answer> ").strip()
        except EOFError:
            print("\n(stdin closed before planner finished)", file=sys.stderr)
            return 3
        step = run_planner_step(
            graph,
            conversation_id=conv_id,
            idea=None,
            profile=None,
            prior_schema=step.new_schema,
            user_message=answer,
            previous_target_field=prev_target,
        )
        _print_step(step)
        prev_target = step.target_field

    print("\n--- final schema ---")
    print(json.dumps(step.new_schema, indent=2, default=str))
    print(f"\nstatus: {'finalized' if step.finalized else 'aborted'}")
    return 0 if step.finalized else 1


if __name__ == "__main__":
    raise SystemExit(main())
