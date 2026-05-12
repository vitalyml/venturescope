"""Tool definitions exposed to the router agent."""

from __future__ import annotations

from venturescope.llm.tools import ToolParam
from venturescope.router.config import (
    MAX_ANSWER_OPTIONS,
    MIN_ANSWER_OPTIONS,
)


def build_tools(profile_names: list[str]) -> list[ToolParam]:
    return [
        ToolParam(
            name="classify",
            description=(
                "Classify a business idea into concrete revenue model profiles. "
                "Estimate a probability distribution across loaded profiles and reasoning."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "idea": {"type": "string", "description": "The business idea to classify"},
                    "context": {
                        "type": "string",
                        "description": "Additional context gathered from user clarifications",
                    },
                    "profile_scores": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "profile_name": {
                                    "type": "string",
                                    "enum": profile_names,
                                },
                                "score": {
                                    "type": "number",
                                    "minimum": 0,
                                    "maximum": 100,
                                    "description": "Estimated probability percent for this profile",
                                },
                            },
                            "required": ["profile_name", "score"],
                            "additionalProperties": False,
                        },
                        "description": (
                            "Scores for all plausible concrete profiles; should sum to 100"
                        ),
                    },
                    "reasoning": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Short reason for the profile score distribution",
                    },
                },
                "required": ["idea", "profile_scores", "reasoning"],
                "additionalProperties": False,
            },
        ),
        ToolParam(
            name="ask_user",
            description=(
                "Ask the user a short clarifying question with predefined answer options "
                "shown as buttons. Use when the answer is one of a small, enumerable set "
                "(e.g. B2B vs B2C, subscription vs one-time). "
                "The user may also type a custom answer."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Short English question, no jargon",
                    },
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": MIN_ANSWER_OPTIONS,
                        "maxItems": MAX_ANSWER_OPTIONS,
                        "description": "English answer options",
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
                        "description": "Short English reason why this question is needed now",
                    },
                },
                "required": ["question", "options", "question_kind", "reason"],
                "additionalProperties": False,
            },
        ),
        ToolParam(
            name="ask_open",
            description=(
                "Ask the user an open-ended question that requires a free-text description. "
                "Use instead of ask_user when no small set of options covers the answer — "
                "for example, asking what the product does, who the target customer is, or "
                "how the pricing works in their specific model."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Open-ended English question, no jargon",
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
                        "description": "Short English reason why a free-text answer is needed",
                    },
                },
                "required": ["question", "question_kind", "reason"],
                "additionalProperties": False,
            },
        ),
        ToolParam(
            name="submit_final_answer",
            description=(
                "Submit a resolved concrete revenue profile result. The final "
                "profiles and confidence are computed from the latest classifier "
                "distribution by the router controller."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "reasoning": {"type": "string"},
                },
                "required": ["reasoning"],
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
