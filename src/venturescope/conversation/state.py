"""Conversation graph state."""

from __future__ import annotations

from typing import Any, ClassVar, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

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


__all__ = [
    "ConversationState",
    "Msg",
]
