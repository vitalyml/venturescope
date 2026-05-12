"""Conversation graph state."""

from __future__ import annotations

from typing import Any, ClassVar, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from venturescope.conversation.router_adapter import RouterAdapterSession
from venturescope.planner.schema import BusinessIdea


class Msg(BaseModel):
    role: str
    content: str
    seq: int


class ConversationState(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    conversation_id: UUID
    messages: list[Msg] = Field(default_factory=list)
    detected_profile: str | None = None
    detected_profile_confidence: float | None = None
    prior_schema: dict[str, Any] = Field(default_factory=dict)
    last_user_message: str | None = None
    status: Literal["active", "finalized", "failed"] = "active"
    router_session: RouterAdapterSession | None = None
    router_rationale: str | None = None
    assistant_reply: str | None = None
    suggested_answers: list[str] = Field(default_factory=list)
    new_schema: dict[str, Any] | None = None
    business_idea: BusinessIdea | None = None
    planner_initialized: bool = False
    planner_target_field: str | None = None
    planner_dynamic_decompositions: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    # Per-turn list of web searches the planner ran; surfaced to the progress UI.
    # Overwritten every turn; not load-bearing for correctness.
    planner_turn_searches: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("router_session", mode="before")
    @classmethod
    def _coerce_router_session(cls, v: Any) -> Any:
        # LangGraph deserializes RouterAdapterSession via importlib, which can
        # produce a different class object than the one captured in this model's
        # schema (e.g. after Streamlit module reload). Converting to dict first
        # lets Pydantic reconstruct from the current class, bypassing isinstance.
        if v is None or isinstance(v, dict):
            return v
        if hasattr(v, "model_dump"):
            return v.model_dump(mode="python")
        return v

    @field_validator("business_idea", mode="before")
    @classmethod
    def _coerce_business_idea(cls, v: Any) -> Any:
        if v is None or isinstance(v, dict):
            return v
        if hasattr(v, "model_dump"):
            return v.model_dump(mode="python")
        return v


__all__ = [
    "ConversationState",
    "Msg",
]
