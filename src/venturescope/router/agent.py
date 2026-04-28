"""High-level execution logic for one router LLM agent turn.

Разделение ответственности:
- dialog.py управляет пользовательским диалогом и состоянием RouterSession:
  pending question, ответы пользователя, финальный RouterResult.
- agent.py вызывает модель и нормализует tool calls.
- classifier.py исполняет отдельный классификатор, когда агент вызывает
  инструмент classify.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from loguru import logger

from venturescope.router.classifier import is_reasoning_model
from venturescope.router.config import (
    AGENT_TEMPERATURE,
    MAX_AGENT_COMPLETION_TOKENS,
    MAX_REASONING_COMPLETION_TOKENS,
)
from venturescope.router.models import RouterSession


@dataclass(frozen=True)
class AgentToolCall:
    """Normalized tool call from an assistant message.

    OpenAI SDK возвращает tool calls как SDK-объекты. Остальному коду удобнее
    работать с простой структурой: id вызова, имя инструмента и JSON-строка с
    аргументами.
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class AgentTurn:
    """Result of one LLM agent turn.

    ``assistant_message`` хранится в формате, пригодном для последующей отправки
    обратно в Chat Completions history. ``tool_calls`` уже нормализованы.
    """

    assistant_message: dict[str, Any]
    assistant_text: str
    tool_calls: list[AgentToolCall]


def run_agent_turn(session: RouterSession, client: Any) -> AgentTurn:
    """Call the LLM once and return a normalized agent turn.

    Функция не исполняет инструменты сама. Она только получает намерение агента.
    Исполнение инструментов остается в ``dialog.py``, потому что оно меняет
    состояние пользовательского диалога.
    """
    kwargs = _completion_kwargs(session)
    response = client.chat.completions.create(**kwargs)
    message = response.choices[0].message
    assistant_text = (message.content or "").strip() if isinstance(message.content, str) else ""

    if assistant_text:
        logger.info("router agent note: {}", assistant_text)

    tool_calls = [
        AgentToolCall(
            id=tool_call.id,
            name=tool_call.function.name,
            arguments=tool_call.function.arguments or "{}",
        )
        for tool_call in list(message.tool_calls or [])
    ]

    return AgentTurn(
        assistant_message=_assistant_message_to_dict(message),
        assistant_text=assistant_text,
        tool_calls=tool_calls,
    )


def parse_tool_arguments(tool_call: AgentToolCall) -> dict[str, Any]:
    """Parse tool-call JSON arguments into a plain dictionary."""
    try:
        return json.loads(tool_call.arguments or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid tool arguments for {tool_call.name}: {exc}") from exc


def _completion_kwargs(session: RouterSession) -> dict[str, Any]:
    """Build Chat Completions kwargs for the router agent model."""
    kwargs: dict[str, Any] = {
        "model": session.agent_model,
        "messages": session.messages,
        "tools": session.tools,
        "parallel_tool_calls": False,
        "max_completion_tokens": (
            MAX_REASONING_COMPLETION_TOKENS
            if is_reasoning_model(session.agent_model)
            else MAX_AGENT_COMPLETION_TOKENS
        ),
    }
    if not is_reasoning_model(session.agent_model):
        kwargs["temperature"] = AGENT_TEMPERATURE
    return kwargs


def _assistant_message_to_dict(message: Any) -> dict[str, Any]:
    """Convert an SDK assistant message into serializable chat history format."""
    payload: dict[str, Any] = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": tool_call.type,
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
            for tool_call in message.tool_calls
        ]
    return payload
