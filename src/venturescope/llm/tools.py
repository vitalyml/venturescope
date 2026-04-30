"""Provider-agnostic types for LLM tool calling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from venturescope.llm.errors import LLMInvalidOutputError


class ToolParam(BaseModel, frozen=True):
    """Provider-agnostic tool definition passed to the model."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """A single tool call returned by the model."""

    id: str
    name: str
    arguments: str  # JSON string

    def parsed_arguments(self) -> dict[str, Any]:
        try:
            return json.loads(self.arguments or "{}")
        except json.JSONDecodeError as exc:
            raise LLMInvalidOutputError(f"Invalid tool arguments for {self.name}: {exc}") from exc


@dataclass
class ToolTurnResult:
    """Result of one agent turn that may include tool calls."""

    text: str
    tool_calls: list[ToolCall]
    assistant_message: dict[str, Any]  # provider-specific, for appending to chat history
