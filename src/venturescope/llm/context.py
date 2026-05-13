"""Conversation ID context helpers for LLM-related logging."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import UUID

conversation_id_var: ContextVar[str | None] = ContextVar(
    "venturescope_conversation_id",
    default=None,
)


def current_conversation_id() -> str:
    """Return the active conversation ID or a log-friendly fallback."""

    # We use "unknown" in logs so downstream structured logging always has a
    # stable string value even when no conversation scope has been installed.
    return conversation_id_var.get() or "unknown"


@contextmanager
def conversation_id_scope(value: str | UUID) -> Iterator[None]:
    """Temporarily bind a conversation ID for the current context."""

    token = conversation_id_var.set(str(value))
    try:
        yield
    finally:
        conversation_id_var.reset(token)
