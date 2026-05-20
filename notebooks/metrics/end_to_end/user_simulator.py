"""Mechanical user simulator for end-to-end planner evaluation.

Resolves how a "founder" replies to each ``ask_user`` interrupt by combining
the profile's ``source_preference`` rule with a per-case ``known_facts``
persona. See ``notebooks/metrics/end_to_end/README.md`` "Симулятор
пользователя (Q5)" for the full algorithm.

Design:
- WEB-skip is decided MECHANICALLY (no LLM): if the asked field has
  ``source_preference[0] == WEB`` and the planner has no prior ``search``
  attempt for it, simulator declines. This by-design catches "planner
  skipped search for a web-field".
- Otherwise, the simulator LLM phrases a natural answer using
  ``known_facts`` as the founder's persona context.
- ``user_dont_know`` is NOT decided by the simulator — it's read post-run
  from the planner's own ``attempts[].outcome`` ("no_data" / "low_confidence").
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from venturescope.llm.client import LLMClient

from eval_cases import EndToEndEvalCase


class SimulatorAnswer(BaseModel):
    """One simulated user answer to a planner ask_user interrupt."""

    text: str
    web_skip_triggered: bool = False
    primary_source: str = "USER"  # "WEB" or "USER", from profile.field_acquisition
    prior_search_attempted: bool = False


def _normalize_field_acquisition(
    profile: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    if not profile:
        return {}
    fa = profile.get("field_acquisition")
    if not isinstance(fa, Mapping):
        return {}
    return {str(k): dict(v) for k, v in fa.items() if isinstance(v, Mapping)}


def _resolve_primary_source(
    field_acquisition: Mapping[str, Mapping[str, Any]],
    target_field: str,
) -> str:
    """Return 'WEB' or 'USER'. Default = 'USER' if field is unspecified."""
    entry = field_acquisition.get(target_field)
    if not entry:
        return "USER"
    pref = entry.get("source_preference")
    if not pref:
        return "USER"
    first = pref[0] if isinstance(pref, list | tuple) and pref else "USER"
    return str(first).upper()


def _has_prior_search(
    attempts: Mapping[str, Any] | None,
    target_field: str,
    target_component: str | None,
) -> bool:
    """Return True if the planner already executed a search for this field.

    Checks both the field-level bucket and the component-keyed sub-bucket
    (``f"{target_field}#{component}"``).
    """
    if not attempts:
        return False
    keys: list[str] = [target_field]
    if target_component:
        keys.append(f"{target_field}#{target_component}")
    for key in keys:
        bucket = attempts.get(key)
        if not bucket:
            continue
        for item in bucket:
            action = (
                getattr(item, "action", None)
                if not isinstance(item, Mapping)
                else item.get("action")
            )
            if action == "search":
                return True
    return False


_FOUNDER_SYSTEM_PROMPT = """\
You are roleplaying a startup founder being asked questions by a financial \
modeling assistant. Stay strictly in character.

Rules:
- Use the FACTS YOU KNOW (provided below) when they are relevant. Quote \
numbers and details directly from them.
- If asked something not covered by your facts but a real founder would have \
a rough sense of (e.g., your own market positioning, your launch plan), give \
a brief, honest estimate framed as a guess.
- If asked an industry benchmark you would not know off the top of your head \
(e.g., typical CAC for niche X, average churn in segment Y, market salary \
for role Z in city W), say something like "I don't have a precise number — \
please look up industry benchmarks" and DO NOT invent a number.
- Keep answers SHORT (1-3 sentences). No lists, no headers, no markdown.
- Plain natural English. Do not address the assistant by name.
"""


def _build_user_prompt(case: EndToEndEvalCase, question: str) -> str:
    facts_block = "\n".join(f"- {key}: {value}" for key, value in case.known_facts.items())
    return (
        f"YOUR BUSINESS:\n{case.idea}\nLocation: {case.location}\n"
        f"Reporting currency: {case.currency}\n\n"
        f"FACTS YOU KNOW:\n{facts_block}\n\n"
        f"ASSISTANT'S QUESTION:\n{question}\n\n"
        "Reply in character as the founder. 1-3 sentences."
    )


_WEB_SKIP_REPLY = (
    "I don't have a precise number for that — that's the kind of thing "
    "where industry benchmarks would help. Could you look it up?"
)


def simulate_user_answer(
    *,
    case: EndToEndEvalCase,
    profile: Mapping[str, Any] | None,
    target_field: str,
    target_component: str | None,
    question: str,
    prior_attempts: Mapping[str, Any] | None,
    llm: LLMClient,
) -> SimulatorAnswer:
    """Produce one simulated answer to the planner's ask_user interrupt."""
    field_acquisition = _normalize_field_acquisition(profile)
    primary_source = _resolve_primary_source(field_acquisition, target_field)
    prior_search = _has_prior_search(prior_attempts, target_field, target_component)

    if primary_source == "WEB" and not prior_search:
        return SimulatorAnswer(
            text=_WEB_SKIP_REPLY,
            web_skip_triggered=True,
            primary_source=primary_source,
            prior_search_attempted=False,
        )

    user_prompt = _build_user_prompt(case, question)
    text = llm.complete(
        _FOUNDER_SYSTEM_PROMPT,
        user_prompt,
        temperature=0.2,
    )
    return SimulatorAnswer(
        text=str(text).strip(),
        web_skip_triggered=False,
        primary_source=primary_source,
        prior_search_attempted=prior_search,
    )


__all__ = ["SimulatorAnswer", "simulate_user_answer"]
