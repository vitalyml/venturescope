"""LLM client protocol."""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    """Business-agnostic protocol for language-model clients."""

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        """Return a plain-text completion for the ``(system, user)`` prompt pair."""

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        """Return a ``schema``-validated structured response for ``(system, user)``."""
