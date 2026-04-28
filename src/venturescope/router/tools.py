"""OpenAI tool schemas exposed to the router agent."""

from __future__ import annotations

from typing import Any

from venturescope.router.config import (
    MAX_ANSWER_OPTIONS,
    MAX_SELECTED_PROFILES,
    MIN_ANSWER_OPTIONS,
    MIN_SELECTED_PROFILES,
    PERCENT_MIN,
    PERCENT_TOTAL,
)


def build_tools(profile_names: list[str]) -> list[dict[str, Any]]:
    return [
        _function_tool(
            name="classify",
            description=(
                "Classify a business idea into concrete revenue model profiles. "
                "Returns probability distribution across loaded profiles and reasoning."
            ),
            properties={
                "idea": {"type": "string", "description": "The business idea to classify"},
                "context": {
                    "type": "string",
                    "description": "Additional context gathered from user clarifications",
                },
            },
            required=["idea"],
        ),
        _function_tool(
            name="ask_user",
            description=(
                "Ask the user a short clarifying question. The UI may show options "
                "as buttons and may also let the user type a custom answer."
            ),
            properties={
                "question": {"type": "string", "description": "Short question, no jargon"},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": MIN_ANSWER_OPTIONS,
                    "maxItems": MAX_ANSWER_OPTIONS,
                    "description": "Answer options",
                },
                "reason": {
                    "type": "string",
                    "description": "Short reason why this question is needed now",
                },
            },
            required=["question", "options", "reason"],
        ),
        _function_tool(
            name="submit_final_answer",
            description="Submit the final classification result. Call this when ready.",
            properties={
                "profiles": {
                    "type": "array",
                    "items": {"type": "string", "enum": profile_names},
                    "minItems": MIN_SELECTED_PROFILES,
                    "maxItems": MAX_SELECTED_PROFILES,
                },
                "confidence": {
                    "type": "integer",
                    "minimum": PERCENT_MIN,
                    "maximum": PERCENT_TOTAL,
                },
                "reasoning": {"type": "string"},
            },
            required=["profiles", "confidence", "reasoning"],
        ),
    ]


def _function_tool(
    *,
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }
