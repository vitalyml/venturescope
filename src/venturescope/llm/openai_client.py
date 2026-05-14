"""OpenAI-backed implementation of :class:`LLMClient`."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from venturescope.llm.client import GroundedResult
from venturescope.llm.errors import (
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
)
from venturescope.llm.logging_decorator import _extract_usage, _last_usage_var
from venturescope.llm.tools import ToolCall, ToolParam, ToolTurnResult

T = TypeVar("T", bound=BaseModel)


class OpenAIClient:
    """OpenAI client using the raw OpenAI SDK throughout."""

    def __init__(
        self,
        model: str,
        api_key: str | None,
        timeout: float,
        openai_client: Any | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._openai_client = openai_client

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            from openai import OpenAI  # type: ignore[attr-defined]

            self._openai_client = OpenAI(api_key=self._api_key, timeout=self._timeout)
        return self._openai_client

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        try:
            response = self._get_openai_client().chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
            )
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc)) from exc
        except Exception as exc:
            if _is_timeout(exc):
                raise LLMTimeoutError(str(exc)) from exc
            raise LLMError(str(exc)) from exc
        _last_usage_var.set(_extract_usage(response))
        return response.choices[0].message.content or ""

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        try:
            response = self._get_openai_client().beta.chat.completions.parse(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format=schema,
                temperature=temperature,
            )
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc)) from exc
        except ValidationError as exc:
            raise LLMInvalidOutputError(
                f"Structured output failed validation for {schema.__name__}: {exc}"
            ) from exc
        except Exception as exc:
            if _is_timeout(exc):
                raise LLMTimeoutError(str(exc)) from exc
            if _is_output_parse_error(exc):
                raise LLMInvalidOutputError(str(exc)) from exc
            raise LLMError(str(exc)) from exc

        result = response.choices[0].message.parsed
        if result is None:
            raise LLMInvalidOutputError(f"Structured output returned None for {schema.__name__}")
        _last_usage_var.set(_extract_usage(response))
        return result

    def chat_completion(self, **kwargs: Any) -> Any:
        try:
            response = self._get_openai_client().chat.completions.create(**kwargs)
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc)) from exc
        except Exception as exc:
            if _is_timeout(exc):
                raise LLMTimeoutError(str(exc)) from exc
            raise LLMError(str(exc)) from exc
        _last_usage_var.set(_extract_usage(response))
        return response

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
            "messages": messages,
            "tools": [_tool_param_to_openai(t) for t in tools],
            "parallel_tool_calls": False,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_completion_tokens"] = max_tokens
        try:
            response = self._get_openai_client().chat.completions.create(**kwargs)
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc)) from exc
        except Exception as exc:
            if _is_timeout(exc):
                raise LLMTimeoutError(str(exc)) from exc
            raise LLMError(str(exc)) from exc

        message = response.choices[0].message
        text = (message.content or "").strip() if isinstance(message.content, str) else ""
        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments or "{}",
            )
            for tc in (message.tool_calls or [])
        ]
        _last_usage_var.set(_extract_usage(response))
        return ToolTurnResult(
            text=text,
            tool_calls=tool_calls,
            assistant_message=_message_to_dict(message),
        )

    def grounded_web_search(
        self,
        query: str,
        *,
        location: str | None = None,
    ) -> GroundedResult:
        raise NotImplementedError(
            "OpenAIClient does not support grounded web search; use GeminiClient."
        )

    def extract_url_content(
        self,
        url: str,
        *,
        query: str | None = None,
    ) -> GroundedResult:
        raise NotImplementedError("OpenAIClient does not support URL extraction; use GeminiClient.")


def _tool_param_to_openai(tool: ToolParam) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _message_to_dict(message: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": tc.type,
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in message.tool_calls
        ]
    return payload


def _is_timeout(exc: BaseException) -> bool:
    return "timeout" in type(exc).__name__.lower()


def _is_output_parse_error(exc: BaseException) -> bool:
    return type(exc).__name__ in {"OutputParserException", "OutputParserError"}
