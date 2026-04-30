"""Tool definitions exposed to the router agent."""

from __future__ import annotations

from venturescope.llm.tools import ToolParam
from venturescope.router.config import (
    MAX_ANSWER_OPTIONS,
    MAX_SELECTED_PROFILES,
    MIN_ANSWER_OPTIONS,
    MIN_SELECTED_PROFILES,
    PERCENT_MIN,
    PERCENT_TOTAL,
)


def build_tools(profile_names: list[str]) -> list[ToolParam]:
    return [
        ToolParam(
            name="classify",
            description=(
                "Classify a business idea into concrete revenue model profiles. "
                "Returns probability distribution across loaded profiles and reasoning."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "idea": {"type": "string", "description": "The business idea to classify"},
                    "context": {
                        "type": "string",
                        "description": "Additional context gathered from user clarifications",
                    },
                },
                "required": ["idea"],
                "additionalProperties": False,
            },
        ),
        ToolParam(
            name="ask_user",
            description=(
                "Ask the user a short clarifying question. The UI may show options "
                "as buttons and may also let the user type a custom answer."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Short question, no jargon"},
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": MIN_ANSWER_OPTIONS,
                        "maxItems": MAX_ANSWER_OPTIONS,
                        "description": "Answer options",
                    },
                    "question_kind": {
                        "type": "string",
                        "enum": [
                            "product_context",
                            "customer_context",
                            "monetization",
                            "mixed_model",
                            "finish_or_continue",
                        ],
                        "description": "Type of clarification being asked",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short reason why this question is needed now",
                    },
                },
                "required": ["question", "options", "question_kind", "reason"],
                "additionalProperties": False,
            },
        ),
        ToolParam(
            name="submit_final_answer",
            description="Submit the final classification result. Call this when ready.",
            parameters={
                "type": "object",
                "properties": {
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
                "required": ["profiles", "confidence", "reasoning"],
                "additionalProperties": False,
            },
        ),
        ToolParam(
            name="submit_unresolved_answer",
            description=(
                "Finish without selecting a concrete revenue profile when the revenue "
                "scheme is not defined, insufficient, outside taxonomy, or the user "
                "chose to stop."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "resolution": {
                        "type": "string",
                        "enum": [
                            "insufficient_information",
                            "monetization_not_defined",
                            "out_of_taxonomy",
                            "user_chose_to_stop",
                        ],
                    },
                    "missing_fields": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "product",
                                "customer",
                                "monetization",
                                "pricing",
                                "ownership",
                            ],
                        },
                    },
                    "reasoning": {"type": "string"},
                },
                "required": ["resolution", "missing_fields", "reasoning"],
                "additionalProperties": False,
            },
        ),
    ]
