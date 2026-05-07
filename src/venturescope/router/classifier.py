"""Revenue profile classifier based on single-token log probabilities."""

from __future__ import annotations

import math
from typing import Any

from venturescope.llm.client import ChatCompletionClient
from venturescope.observability.logging import get_logger
from venturescope.router.config import (
    CLASSIFIER_MAX_COMPLETION_TOKENS,
    CLASSIFIER_TEMPERATURE,
    LABEL_PROB_SMOOTHING,
    MAX_TOP_LOGPROBS,
    PERCENT_MIN,
    PERCENT_TOTAL,
    REASONING_MODEL_PREFIXES,
)

logger = get_logger(__name__)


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


def high_confidence_threshold(profile_count: int, smoothing: float = LABEL_PROB_SMOOTHING) -> int:
    if profile_count <= PERCENT_MIN:
        return PERCENT_TOTAL
    ceiling = (1 - smoothing) + smoothing / profile_count
    return int(math.floor(ceiling * PERCENT_TOTAL))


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
        return f"The strongest token-level support points to {top_name} as the main revenue model."
    second_name, _ = ranked[1]
    return (
        f"The top concrete model is {top_name}, with {second_name} "
        "as the nearest secondary candidate."
    )


def extract_label_probs(
    choice: Any,
    allowed_labels: set[str],
    smoothing: float = LABEL_PROB_SMOOTHING,
) -> dict[str, float]:
    content_logprobs = choice.logprobs.content if choice.logprobs else None
    if not content_logprobs:
        raise RuntimeError("No logprobs returned")

    selected_token = next(
        (
            token_info
            for token_info in content_logprobs
            if token_info.token.strip() in allowed_labels
        ),
        None,
    )
    if selected_token is None:
        selected_token = next(
            (
                token_info
                for token_info in content_logprobs
                if any(alt.token.strip() in allowed_labels for alt in token_info.top_logprobs or [])
            ),
            None,
        )
    if selected_token is None:
        raise RuntimeError("No allowed-label probability signal found")

    probs = {
        alt.token.strip(): math.exp(alt.logprob)
        for alt in selected_token.top_logprobs or []
        if alt.token.strip() in allowed_labels
    }
    selected_label = selected_token.token.strip()
    if selected_label in allowed_labels:
        probs[selected_label] = max(
            probs.get(selected_label, 0.0), math.exp(selected_token.logprob)
        )

    total = sum(probs.values())
    if total <= 0:
        raise RuntimeError(
            f"Token {selected_token.token!r} produced no allowed-label probability mass"
        )

    observed = {label: probs.get(label, 0.0) / total for label in allowed_labels}
    uniform = 1.0 / len(allowed_labels)
    return {
        label: (1 - smoothing) * observed.get(label, 0.0) + smoothing * uniform
        for label in allowed_labels
    }


def classify(
    *,
    client: ChatCompletionClient,
    model: str,
    idea: str,
    context: str,
    label_to_profile: dict[str, str],
    profile_context: str,
    smoothing: float = LABEL_PROB_SMOOTHING,
) -> dict[str, Any]:
    profile_names = list(label_to_profile.values())
    prompt = build_classifier_prompt(label_to_profile, profile_context)
    user_text = f"Idea:\n{idea}"
    if context:
        user_text += f"\n\nUser-confirmed details:\n{context}"
    labels = set(label_to_profile)

    logger.info("router classifier call started")
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_text},
        ],
        "max_completion_tokens": CLASSIFIER_MAX_COMPLETION_TOKENS,
        "logprobs": True,
        "top_logprobs": min(len(labels), MAX_TOP_LOGPROBS),
    }
    if not is_reasoning_model(model):
        kwargs["temperature"] = CLASSIFIER_TEMPERATURE
    try:
        response = client.chat_completion(**kwargs)
    except Exception as exc:
        logger.exception("router classifier failed")
        raise RuntimeError(f"Router classifier failed: {exc}") from exc

    label_probs = extract_label_probs(response.choices[0], labels, smoothing)
    combined = {profile: label_probs.get(label, 0.0) for label, profile in label_to_profile.items()}

    distribution = probs_to_percent_distribution(combined, profile_names)
    threshold = high_confidence_threshold(len(profile_names), smoothing)

    logger.info("router classifier distribution: {}", distribution)
    return {
        "distribution": distribution,
        "reasoning": route_reasoning(distribution, threshold),
        "evidence": {
            "classifier": {
                profile: round(combined.get(profile, 0.0), 4) for profile in profile_names
            }
        },
        "threshold": threshold,
    }
