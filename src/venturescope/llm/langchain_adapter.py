"""LangChain BaseChatModel adapter over LLMClient."""

from __future__ import annotations

import json
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, PrivateAttr

from venturescope.llm.client import LLMClient
from venturescope.llm.tools import ToolParam, ToolTurnResult

T = TypeVar("T", bound=BaseModel)


class LLMClientChatModel(BaseChatModel):
    """Wraps :class:`LLMClient` as a LangChain ``BaseChatModel``.

    Enables ``bind_tools``, ``with_structured_output``, and LangGraph
    prebuilt agents without replacing the underlying protocol.
    """

    _client: LLMClient = PrivateAttr()

    def __init__(self, *, client: LLMClient, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client = client

    @property
    def _llm_type(self) -> str:
        return "venturescope-llm-client"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools: list[ToolParam] | None = kwargs.get("tools")
        if tools:
            result = self._client.complete_with_tools(
                messages=_to_openai_dicts(messages),
                tools=tools,
                temperature=kwargs.get("temperature"),
                max_tokens=kwargs.get("max_tokens"),
            )
            return _tool_turn_to_chat_result(result)

        system, user = _extract_system_user(messages)
        temperature: float = kwargs.get("temperature", 0.2)
        text = self._client.complete(system, user, temperature=temperature)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def with_structured_output(  # type: ignore[override]
        self,
        schema: type[T],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Delegate to :meth:`LLMClient.structured`."""
        from langchain_core.runnables import RunnableLambda

        client = self._client

        def _call(messages: list[BaseMessage]) -> T:
            system, user = _extract_system_user(messages)
            return client.structured(system, user, schema)

        return RunnableLambda(_call)

    def bind_tools(  # type: ignore[override]
        self,
        tools: list[ToolParam | dict[str, Any]],
        **kwargs: Any,
    ) -> LLMClientChatModel:
        normalized: list[ToolParam] = [
            t if isinstance(t, ToolParam) else ToolParam(**t) for t in tools
        ]
        return self.bind(tools=normalized, **kwargs)  # type: ignore[return-value]


def _extract_system_user(messages: list[BaseMessage]) -> tuple[str, str]:
    system_parts: list[str] = []
    user_parts: list[str] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            system_parts.append(str(msg.content))
        elif isinstance(msg, HumanMessage):
            user_parts.append(str(msg.content))
    return "\n".join(system_parts), "\n".join(user_parts)


def _to_openai_dicts(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            result.append({"role": "system", "content": str(msg.content)})
        elif isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage):
            entry: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            result.append(entry)
        elif isinstance(msg, ToolMessage):
            result.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": str(msg.content),
                }
            )
    return result


def _tool_turn_to_chat_result(result: ToolTurnResult) -> ChatResult:
    if result.tool_calls:
        lc_tool_calls = [
            {
                "id": tc.id,
                "name": tc.name,
                "args": json.loads(tc.arguments or "{}"),
                "type": "tool_call",
            }
            for tc in result.tool_calls
        ]
        message = AIMessage(content=result.text, tool_calls=lc_tool_calls)
    else:
        message = AIMessage(content=result.text)
    return ChatResult(generations=[ChatGeneration(message=message)])
