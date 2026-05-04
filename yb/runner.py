from __future__ import annotations

import logging
import sys
import uuid
from collections.abc import Callable
from datetime import date
from typing import Any

from langgraph.types import Command

from .agent import compile_graph, initial_state
from .schema import BusinessIdea, State

log = logging.getLogger(__name__)

UserPrompter = Callable[[dict[str, Any]], str]


def _stdin_prompter(payload: dict[str, Any]) -> str:
    print("\n--- agent needs your input ---", file=sys.stderr)
    print(f"Field: {payload.get('field')}", file=sys.stderr)
    if payload.get("reasoning"):
        print(f"Why: {payload['reasoning']}", file=sys.stderr)
    print(f"Q: {payload.get('question')}", file=sys.stderr)
    print("> ", end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().rstrip("\n")


def run(
    idea: BusinessIdea,
    *,
    thread_id: str | None = None,
    prompter: UserPrompter | None = None,
) -> State:
    """Drive the graph end-to-end, handling interrupts via `prompter`.

    `prompter(payload) -> str` is what swaps stdin for `st.chat_input` later.
    """
    graph = compile_graph()
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    prompter = prompter or _stdin_prompter

    state_input: Any = initial_state(idea)
    while True:
        result = graph.invoke(state_input, config=config)
        interrupts = result.get("__interrupt__")
        if not interrupts:
            return result  # type: ignore[return-value]
        # Resume each pending interrupt; the runner only handles one ask at a time.
        payload = interrupts[0].value
        answer = prompter(payload if isinstance(payload, dict) else {"question": str(payload)})
        state_input = Command(resume=answer)


def demo_idea() -> BusinessIdea:
    return BusinessIdea(
        description="Specialty coffee point in a 10 sqm kiosk format",
        location="Moscow, Russia",
        currency="RUB",
        target_audience="office workers and commuters near metro stations",
        capex_budget_cap=2_000_000.0,
        time_horizon_months=18,
        constraints=[
            "kiosk operates only during host building hours (typically 8:00-22:00)",
            "low-noise grinder required (residential proximity)",
            "no on-site seating",
        ],
        today=date.today(),
        language="en",
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quiet down third-party INFO chatter; keep our own logs visible.
    for name in ("LiteLLM", "litellm", "httpx", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    idea = demo_idea()
    print("\n=== Business idea ===")
    print(idea.model_dump_json(indent=2))

    final = run(idea)

    print("\n=== Final business plan ===")
    print(final["plan"].model_dump_json(indent=2))

    print("\n=== Status ===", final["status"], "after", final["iterations"], "iterations")
    print("\n=== Attempts log ===")
    for field, history in final["attempts"].items():
        print(f"- {field}:")
        for a in history:
            q = a.query_or_question or ""
            q = (q[:90] + "…") if len(q) > 90 else q
            print(f"    [iter={a.iteration}] {a.action} → {a.outcome} | {q}")

    if final["notes"]:
        print("\n=== Reflection notes ===")
        for n in final["notes"]:
            print(f"- {n}")

    return 0
