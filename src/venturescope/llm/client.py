"""LLM client protocol."""

from __future__ import annotations

from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from venturescope.llm.tools import ToolParam, ToolTurnResult

T = TypeVar("T", bound=BaseModel)


class ChatCompletionClient(Protocol):
    """Protocol for raw Chat Completions calls.

    Used by classifier code that needs OpenAI-specific features such as
    token log probabilities, which do not fit the higher-level helpers.
    """

    def chat_completion(self, **kwargs: Any) -> Any:
        """Return a provider-native chat completion response."""


class LLMClient(ChatCompletionClient, Protocol):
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
