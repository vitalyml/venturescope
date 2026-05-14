"""Typed Pydantic arguments for the router agent tool calls.

The agent sends raw JSON to tool calls (e.g. ``classify``, ``ask_user``).
These classes validate that JSON before downstream handlers consume it —
catching malformed agent outputs at the boundary instead of with
``dict.get(...)`` defaults deep in the dialog code.

The JSON Schema for each tool is still owned by :mod:`router.tools` because
OpenAI function calling needs the dynamic ``profile_names`` enum injected
at runtime. These Pydantic classes mirror the same shape and constraints
for downstream type safety.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from venturescope.router.config import (
    MAX_ANSWER_OPTIONS,
    PERCENT_MIN,
    PERCENT_TOTAL,
)
from venturescope.router.models import QuestionKind

UnresolvedResolution = Literal[
    "insufficient_information",
    "monetization_not_defined",
    "out_of_taxonomy",
    "user_chose_to_stop",
]

MissingField = Literal["product", "customer", "monetization", "pricing", "ownership"]


class ProfileScore(BaseModel):
    """One agent-supplied probability score for a single profile."""

    profile_name: str = Field(
        min_length=1,
        description="Profile identifier from the configured concrete profile set",
    )
    score: int = Field(
        ge=PERCENT_MIN,
        le=PERCENT_TOTAL,
        description="Estimated probability percent for this profile (0–100)",
    )


class ClassifyArgs(BaseModel):
    """Arguments for the ``classify`` tool."""

    idea: str = Field(
        min_length=1,
        description="The business idea to classify, as captured from the user",
    )
    context: str = Field(
        default="",
        description="Additional context gathered from user clarifications so far",
    )
    profile_scores: list[ProfileScore] = Field(
        min_length=1,
        description=(
            "Scores for all plausible concrete profiles; should sum to 100. "
            "Estimate probabilities directly from the evidence in idea + context."
        ),
    )
    reasoning: str = Field(
        min_length=1,
        description="Short rationale for the produced profile score distribution",
    )


class AskUserArgs(BaseModel):
    """Arguments for the ``ask_user`` tool (enumerated options).

    The tool's JSON Schema enforces ``minItems = MIN_ANSWER_OPTIONS`` on
    the LLM side; this Pydantic class accepts an empty list because the
    downstream handler injects default options for that case
    (``_default_options_for_question_kind``). Validation here is for
    *shape* (right field types), not for the count of options.
    """

    question: str = Field(
        min_length=1,
        description="Short English clarifying question with no jargon",
    )
    options: list[str] = Field(
        default_factory=list,
        max_length=MAX_ANSWER_OPTIONS,
        description="Short English answer options shown to the user as buttons",
    )
    question_kind: QuestionKind = Field(
        description=(
            "Type of clarification being asked: product_context, "
            "customer_context, monetization, mixed_model, or finish_or_continue"
        ),
    )
    reason: str = Field(
        min_length=1,
        description="Short English rationale for why this question is needed now",
    )


class AskOpenArgs(BaseModel):
    """Arguments for the ``ask_open`` tool (free-text answer)."""

    question: str = Field(
        min_length=1,
        description="Open-ended English question with no jargon",
    )
    question_kind: QuestionKind = Field(
        description=(
            "Type of clarification being asked: product_context, "
            "customer_context, monetization, mixed_model, or finish_or_continue"
        ),
    )
    reason: str = Field(
        min_length=1,
        description="Short English rationale for why a free-text answer is needed",
    )


class SubmitFinalAnswerArgs(BaseModel):
    """Arguments for the ``submit_final_answer`` tool."""

    reasoning: str = Field(
        min_length=1,
        description=(
            "Short rationale for the resolved profile choice. Final profile "
            "names and confidence are computed from the latest classify "
            "distribution by the router controller, not from this field."
        ),
    )


class SubmitUnresolvedArgs(BaseModel):
    """Arguments for the ``submit_unresolved_answer`` tool."""

    resolution: UnresolvedResolution = Field(
        description=(
            "Why the dialog is finishing without a concrete profile: "
            "insufficient_information, monetization_not_defined, "
            "out_of_taxonomy, or user_chose_to_stop"
        ),
    )
    missing_fields: list[MissingField] = Field(
        default_factory=list,
        description=(
            "Which classification dimensions are still missing: any of "
            "product, customer, monetization, pricing, ownership"
        ),
    )
    reasoning: str = Field(
        min_length=1,
        description="Short rationale for finishing without a concrete profile",
    )


__all__ = [
    "AskOpenArgs",
    "AskUserArgs",
    "ClassifyArgs",
    "MissingField",
    "ProfileScore",
    "SubmitFinalAnswerArgs",
    "SubmitUnresolvedArgs",
    "UnresolvedResolution",
]
