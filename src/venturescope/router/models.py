"""Public contracts for the dialog router."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from venturescope.llm.tools import ToolParam
from venturescope.router.config import (
    DEFAULT_AGENT_MODEL,
    DEFAULT_CLASSIFIER_MODEL,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_QUESTIONS,
    LABEL_PROB_SMOOTHING,
    MAX_SELECTED_PROFILES,
    PERCENT_MIN,
    PERCENT_TOTAL,
)


class AnswerKind(str, Enum):
    OPTION = "option"
    TEXT = "text"


class RouterStepStatus(str, Enum):
    QUESTION = "question"
    COMPLETE = "complete"
    ERROR = "error"


class RouterResolution(str, Enum):
    RESOLVED = "resolved"
    INSUFFICIENT_INFORMATION = "insufficient_information"
    MONETIZATION_NOT_DEFINED = "monetization_not_defined"
    OUT_OF_TAXONOMY = "out_of_taxonomy"
    USER_CHOSE_TO_STOP = "user_chose_to_stop"


class QuestionKind(str, Enum):
    PRODUCT_CONTEXT = "product_context"
    CUSTOMER_CONTEXT = "customer_context"
    MONETIZATION = "monetization"
    MIXED_MODEL = "mixed_model"
    FINISH_OR_CONTINUE = "finish_or_continue"


class AnswerOption(BaseModel):
    id: str
    label: str


class RouterQuestion(BaseModel):
    text: str
    options: list[AnswerOption] = Field(default_factory=list)
    allow_free_text: bool = True
    reason: str | None = None
    question_kind: QuestionKind | None = None


class UserAnswer(BaseModel):
    kind: AnswerKind
    option_id: str | None = None
    text: str | None = None

    @model_validator(mode="after")
    def validate_answer(self) -> UserAnswer:
        if self.kind == AnswerKind.OPTION and not self.option_id:
            raise ValueError("option answer requires option_id")
        if self.kind == AnswerKind.TEXT and not self.text:
            raise ValueError("text answer requires text")
        return self


class ProfileMatch(BaseModel):
    profile_name: str
    probability: int = Field(ge=PERCENT_MIN, le=PERCENT_TOTAL)


class DialogueTurn(BaseModel):
    role: Literal["user", "router"]
    content: str
    options: list[AnswerOption] | None = None
    selected_option_id: str | None = None
    reason: str | None = None
    question_kind: QuestionKind | None = None


class RouterResult(BaseModel):
    selected_profiles: list[ProfileMatch] = Field(
        default_factory=list, max_length=MAX_SELECTED_PROFILES
    )
    all_profile_probabilities: dict[str, int] = Field(default_factory=dict)
    agent_confidence: int | None = Field(default=None, ge=PERCENT_MIN, le=PERCENT_TOTAL)
    dialogue: list[DialogueTurn] = Field(default_factory=list)
    reasoning: str
    resolution: RouterResolution = RouterResolution.RESOLVED
    missing_fields: list[str] = Field(default_factory=list)
    error: str | None = None


class RouterSession(BaseModel):
    initial_idea: str
    label_to_profile: dict[str, str]
    profile_context: str
    messages: list[dict[str, Any]]
    tools: list[ToolParam] = Field(default_factory=list)
    dialogue: list[DialogueTurn] = Field(default_factory=list)
    last_distribution: dict[str, int] | None = None
    needs_classification: bool = True
    pending_question: RouterQuestion | None = None
    pending_tool_call_id: str | None = None
    question_count: int = 0
    max_questions: int = DEFAULT_MAX_QUESTIONS
    iteration_count: int = 0
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    agent_model: str = DEFAULT_AGENT_MODEL
    classifier_model: str = DEFAULT_CLASSIFIER_MODEL
    label_prob_smoothing: float = LABEL_PROB_SMOOTHING


class RouterStep(BaseModel):
    status: RouterStepStatus
    session: RouterSession
    question: RouterQuestion | None = None
    result: RouterResult | None = None
    error: str | None = None
