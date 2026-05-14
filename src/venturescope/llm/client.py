"""LLM client protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from venturescope.llm.tools import ToolParam, ToolTurnResult

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class GroundingUrl:
    url: str
    title: str | None


@dataclass(frozen=True, slots=True)
class GroundedResult:
    text: str
    grounding_urls: list[GroundingUrl]


class LLMClient(Protocol):
    """Business-agnostic protocol for language-model clients."""

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        """Return a plain-text completion for the ``(system, user)`` prompt pair."""
        ...

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        """Return a ``schema``-validated structured response for ``(system, user)``."""
        ...

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolParam],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ToolTurnResult:
        """Run one agent turn and return text plus any tool calls.

        ``temperature=None`` skips the parameter entirely, which is required for
        reasoning models that do not accept a temperature setting.
        """
        ...

    def grounded_web_search(
        self,
        query: str,
        *,
        location: str | None = None,
    ) -> GroundedResult:
        """Return a grounded web search result for the query."""
        ...

    def extract_url_content(
        self,
        url: str,
        *,
        query: str | None = None,
    ) -> GroundedResult:
        """Return grounded extracted content for a URL."""
        ...
