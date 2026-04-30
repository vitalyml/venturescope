"""Anthropic Claude — шаблон для нового провайдера.

Скопируй класс, добавь `anthropic` в зависимости, готово.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

from pydantic import BaseModel

from venturescope.llm.tools import ToolCall, ToolParam, ToolTurnResult

T = TypeVar("T", bound=BaseModel)


class AnthropicClient:
    def __init__(self, model: str, api_key: str, max_tokens: int = 1024) -> None:
        self._model = model
        self._max_tokens = max_tokens
        import anthropic

        self._sdk = anthropic.Anthropic(api_key=api_key)

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        response = self._sdk.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return response.content[0].text

    def structured(self, system: str, user: str, schema: type[T], *, temperature: float = 0.0) -> T:
        tool = {"name": "output", "description": ".", "input_schema": schema.model_json_schema()}
        response = self._sdk.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
            tools=[tool],
            tool_choice={"type": "tool", "name": "output"},
        )
        return schema.model_validate(
            next(b.input for b in response.content if b.type == "tool_use")
        )

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolParam],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ToolTurnResult:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens or self._max_tokens,
            "tools": [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ],
            "messages": messages,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = self._sdk.messages.create(**kwargs)

        return ToolTurnResult(
            text=next((b.text for b in response.content if b.type == "text"), ""),
            tool_calls=[
                ToolCall(id=b.id, name=b.name, arguments=json.dumps(b.input))
                for b in response.content
                if b.type == "tool_use"
            ],
            assistant_message={"role": "assistant", "content": response.content},
        )

    def chat_completion(self, **kwargs: Any) -> Any:
        raise NotImplementedError("Anthropic does not expose token logprobs.")
