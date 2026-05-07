"""Lightweight intake guard for messages outside VentureScope's scope."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from venturescope.llm.client import LLMClient
from venturescope.observability.logging import get_logger

OFF_TOPIC_REDIRECT_REPLY = (
    "I can help classify and model a startup business idea. "
    "Please describe what the business sells and how it earns money."
)

logger = get_logger(__name__)


class IntakeRelevance(BaseModel):
    is_off_topic: bool


def is_off_topic_message(
    text: str | None,
    llm: LLMClient,
    *,
    question_text: str | None = None,
) -> bool:
    """Return True only when the model identifies a clear out-of-scope request."""
    if not text or not text.strip():
        return False

    prompt = (
        "You decide whether a user message is outside VentureScope's scope.\n"
        "VentureScope helps classify and model startup/business ideas.\n"
        "Return is_off_topic=false when the message is a business idea, startup idea, "
        "company description, product/service description, customer description, pricing or "
        "revenue detail, or a sparse business idea that needs clarification.\n"
        "Return is_off_topic=true only when the user is clearly asking for unrelated help "
        "or content and is not providing information for startup financial modeling.\n"
        "Do not require monetization evidence; sparse ideas are still in scope.\n"
    )
    if question_text:
        prompt += (
            "A classification question is currently pending. Return is_off_topic=false if "
            "the message answers that question, even briefly. Return is_off_topic=true if "
            "the message ignores the pending question and asks for unrelated help.\n"
        )

    user = f"User message: {text.strip()}"
    if question_text:
        user = f"Pending question: {question_text.strip()}\n{user}"

    try:
        result = llm.structured(prompt, user, IntakeRelevance, temperature=0.0)
    except Exception as exc:
        logger.warning(
            "conversation.intake_relevance_unavailable error_class={}",
            type(exc).__name__,
        )
        return False
    return result.is_off_topic


def pending_open_router_question(session_payload: Mapping[str, Any] | None) -> str | None:
    """Return the pending router question when it expects free text without options."""
    if not session_payload:
        return None

    pending = session_payload.get("pending_question")
    if not isinstance(pending, Mapping):
        return None

    text = pending.get("text")
    options = pending.get("options")
    allow_free_text = pending.get("allow_free_text", True)
    if isinstance(text, str) and text.strip() and allow_free_text and not options:
        return text.strip()
    return None


def off_topic_redirect_reply(question_text: str | None = None) -> str:
    if question_text is None:
        return OFF_TOPIC_REDIRECT_REPLY
    return f"I can help classify and model a startup business idea. {question_text}"


__all__ = [
    "IntakeRelevance",
    "OFF_TOPIC_REDIRECT_REPLY",
    "is_off_topic_message",
    "off_topic_redirect_reply",
    "pending_open_router_question",
]
