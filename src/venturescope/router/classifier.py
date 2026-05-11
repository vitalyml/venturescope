"""Revenue profile scoring helpers used by the router dialog.

The router agent supplies its own `profile_scores` via a tool call; these
helpers normalize those scores into a percent distribution. The
high-confidence gate is `HIGH_CONFIDENCE_THRESHOLD_PCT` from
`router.config` — a direct constant, not a derived formula. There is no
direct logprobs-based classifier — see
docs/adr/0004-drop-classifier-logprobs.md.
"""

from __future__ import annotations

import math

from venturescope.router.config import (
    PERCENT_TOTAL,
    REASONING_MODEL_PREFIXES,
)


def is_reasoning_model(model: str) -> bool:
    return model.startswith(REASONING_MODEL_PREFIXES)


def build_classifier_prompt(label_to_profile: dict[str, str], profile_context: str) -> str:
    label_map = "\n".join(
        f"{label} = {profile_name}" for label, profile_name in label_to_profile.items()
    )
    labels = ", ".join(label_to_profile)
    return (
        "Classify the main revenue model into one of these concrete profiles:\n"
        f"{label_map}\n\n"
        f"{profile_context}\n\n"
        "Base the choice on revenue mechanics, not product category. Terminology is only a "
        "weak clue; required evidence and explicit positive or negative signals should drive "
        "the classification. "
        "If multiple revenue models are present, choose the strongest primary model. "
        "If unclear, choose the closest concrete model rather than a fallback. "
        f"Reply with exactly one label: {labels}."
    )


def uniform_distribution(profile_names: list[str]) -> dict[str, int]:
    if not profile_names:
        return {}
    base = PERCENT_TOTAL // len(profile_names)
    remainder = PERCENT_TOTAL - base * len(profile_names)
    return {
        name: base + (1 if index < remainder else 0) for index, name in enumerate(profile_names)
    }


def probs_to_percent_distribution(
    prob_map: dict[str, float], profile_names: list[str]
) -> dict[str, int]:
    total = sum(max(prob_map.get(name, 0.0), 0.0) for name in profile_names)
    if total <= 0:
        return uniform_distribution(profile_names)

    normalized = {name: max(prob_map.get(name, 0.0), 0.0) / total for name in profile_names}
    raw = {name: normalized[name] * PERCENT_TOTAL for name in profile_names}
    whole = {name: int(math.floor(value)) for name, value in raw.items()}
    missing = PERCENT_TOTAL - sum(whole.values())
    ranked = sorted(
        profile_names,
        key=lambda name: (raw[name] - whole[name], raw[name]),
        reverse=True,
    )
    for name in ranked[:missing]:
        whole[name] += 1
    return whole


def route_reasoning(distribution: dict[str, int], threshold: int) -> str:
    ranked = sorted(distribution.items(), key=lambda item: -item[1])
    if not ranked:
        return "Router stopped before any concrete classification was available."

    top_name, top_probability = ranked[0]
    if top_probability >= threshold or len(ranked) == 1:
        return f"The strongest agent score points to {top_name} as the main revenue model."
    second_name, _ = ranked[1]
    return (
        f"The top concrete model is {top_name}, with {second_name} "
        "as the nearest secondary candidate."
    )
