"""Helpers for extracting, redacting, truncating, and serialising LLM data.

Also hosts :class:`LoggingLLMClient`, a transparent decorator around any
:class:`~venturescope.llm.client.LLMClient` that emits one structured
``llm.invocation`` log record per inner call.
"""

from __future__ import annotations

import re
import time
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

from venturescope.llm.context import current_conversation_id
from venturescope.llm.tools import ToolParam, ToolTurnResult
from venturescope.observability.logging import get_logger

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input: int | None = None
    output: int | None = None
    cached_input: int | None = None
    reasoning: int | None = None
    total: int | None = None


def _extract_usage(response: object | None) -> TokenUsage:
    try:
        usage = getattr(response, "usage", None)
        if usage is None:
            return TokenUsage()

        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        total_tokens = getattr(usage, "total_tokens", None)

        prompt_tokens_details = getattr(usage, "prompt_tokens_details", None)
        completion_tokens_details = getattr(usage, "completion_tokens_details", None)

        cached_input = getattr(prompt_tokens_details, "cached_tokens", None)
        reasoning = getattr(completion_tokens_details, "reasoning_tokens", None)

        return TokenUsage(
            input=prompt_tokens,
            output=completion_tokens,
            cached_input=cached_input,
            reasoning=reasoning,
            total=total_tokens,
        )
    except Exception:
        return TokenUsage()


def usage_to_dict(usage: TokenUsage) -> dict[str, int | None]:
    return {
        "input": usage.input,
        "output": usage.output,
        "cached_input": usage.cached_input,
        "reasoning": usage.reasoning,
        "total": usage.total,
    }


_REDACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "[REDACTED]"),
    (re.compile(r"Bearer [A-Za-z0-9._-]+"), "[REDACTED]"),
]


def _redact(text: str) -> str:
    result = text
    for pattern, replacement in _REDACTION_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def _truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return f"{text[:limit]}...[truncated {len(text) - limit} chars]"


def _sanitise_text(text: str, limit: int) -> str:
    redacted = _redact(text)
    if limit <= 0:
        return redacted
    return _truncate(redacted, limit)


def _sanitise_payload(value: object, limit: int) -> object:
    if isinstance(value, str):
        return _sanitise_text(value, limit)
    if isinstance(value, dict):
        sanitised: dict[Any, object] = {}
        for key, item in value.items():
            sanitised[key] = _sanitise_payload(item, limit)
        return sanitised
    if isinstance(value, list):
        sanitised_list: list[object] = []
        for item in value:
            sanitised_list.append(_sanitise_payload(item, limit))
        return sanitised_list
    if isinstance(value, tuple):
        sanitised_tuple: list[object] = []
        for item in value:
            sanitised_tuple.append(_sanitise_payload(item, limit))
        return tuple(sanitised_tuple)
    return value


# Side-channel ContextVar populated by inner clients (OpenAIClient / FakeLLMClient)
# immediately before each successful return. The decorator reads this value to
# attach usage to its log line without changing inner-method signatures.
_last_usage_var: ContextVar[TokenUsage | None] = ContextVar(
    "venturescope_llm_last_usage",
    default=None,
)


_logger = get_logger("venturescope.llm.invocation")


def _serialise_response(response: object) -> object:
    """Best-effort serialisation of a raw provider response for logging.

    Tries, in order: pydantic ``model_dump()``, defensive ``dict(response)``,
    then ``str(response)``, falling back to ``repr(response)`` on any failure.
    """

    try:
        if isinstance(response, BaseModel):
            return response.model_dump()
        dump = getattr(response, "model_dump", None)
        if callable(dump):
            try:
                return dump()
            except Exception:
                pass
        try:
            return dict(response)  # type: ignore[call-overload]
        except Exception:
            pass
        return str(response)
    except Exception:
        return repr(response)


def _resolve_model(inner: object) -> str:
    try:
        value = getattr(inner, "_model", None)
        if isinstance(value, str) and value:
            return value
    except Exception:
        pass
    return "unknown"


def _serialise_tool_calls(result: ToolTurnResult) -> list[dict[str, str]]:
    return [{"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in result.tool_calls]


def _emit(fields: dict[str, object]) -> None:
    """Emit a single structured ``llm.invocation`` INFO record.

    Swallows any logging-side failure so the decorator never masks the
    original LLM exception or return value.
    """

    try:
        _logger.bind(**fields).info("llm.invocation")
    except Exception:
        try:
            _logger.opt(exception=True).debug("llm.invocation logging failed")
        except Exception:
            pass


class LoggingLLMClient:
    """Decorator that wraps any ``LLMClient`` and logs every invocation."""

    def __init__(self, inner: Any, max_payload_chars: int) -> None:
        self._inner = inner
        self._max = max_payload_chars

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        limit = self._max
        token = _last_usage_var.set(None)
        started = time.perf_counter()
        response_text: str | None = None
        error: BaseException | None = None
        try:
            response_text = self._inner.complete(system, user, temperature=temperature)
            return response_text
        except Exception as exc:
            error = exc
            raise
        finally:
            usage = _last_usage_var.get() or TokenUsage()
            _last_usage_var.reset(token)
            fields: dict[str, object] = {
                "event": "llm.invocation",
                "conversation_id": current_conversation_id(),
                "method": "complete",
                "model": _resolve_model(self._inner),
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "error_class": type(error).__name__ if error is not None else "",
                "usage": usage_to_dict(usage),
                "system": _sanitise_payload(system, limit),
                "user": _sanitise_payload(user, limit),
                "temperature": temperature,
                "response_text": (
                    _sanitise_payload(response_text, limit) if response_text is not None else None
                ),
            }
            _emit(fields)

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        limit = self._max
        token = _last_usage_var.set(None)
        started = time.perf_counter()
        parsed: T | None = None
        error: BaseException | None = None
        try:
            parsed = self._inner.structured(system, user, schema, temperature=temperature)
            return parsed
        except Exception as exc:
            error = exc
            raise
        finally:
            usage = _last_usage_var.get() or TokenUsage()
            _last_usage_var.reset(token)
            response_text: str | None
            if parsed is not None:
                try:
                    response_text = parsed.model_dump_json()
                except Exception:
                    response_text = None
            else:
                response_text = None
            fields: dict[str, object] = {
                "event": "llm.invocation",
                "conversation_id": current_conversation_id(),
                "method": "structured",
                "model": _resolve_model(self._inner),
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "error_class": type(error).__name__ if error is not None else "",
                "usage": usage_to_dict(usage),
                "system": _sanitise_payload(system, limit),
                "user": _sanitise_payload(user, limit),
                "schema_name": schema.__name__,
                "temperature": temperature,
                "response_text": (
                    _sanitise_payload(response_text, limit) if response_text is not None else None
                ),
            }
            _emit(fields)

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolParam],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ToolTurnResult:
        limit = self._max
        token = _last_usage_var.set(None)
        started = time.perf_counter()
        result: ToolTurnResult | None = None
        error: BaseException | None = None
        try:
            result = self._inner.complete_with_tools(
                messages,
                tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return result
        except Exception as exc:
            error = exc
            raise
        finally:
            usage = _last_usage_var.get() or TokenUsage()
            _last_usage_var.reset(token)
            fields: dict[str, object] = {
                "event": "llm.invocation",
                "conversation_id": current_conversation_id(),
                "method": "complete_with_tools",
                "model": _resolve_model(self._inner),
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "error_class": type(error).__name__ if error is not None else "",
                "usage": usage_to_dict(usage),
                "messages": _sanitise_payload(deepcopy(messages), limit),
                "tools_count": len(tools),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_text": (
                    _sanitise_payload(result.text, limit) if result is not None else None
                ),
                "tool_calls": (
                    _sanitise_payload(_serialise_tool_calls(result), limit)
                    if result is not None
                    else []
                ),
            }
            _emit(fields)

    def chat_completion(self, **kwargs: Any) -> Any:
        limit = self._max
        token = _last_usage_var.set(None)
        started = time.perf_counter()
        response: Any = None
        error: BaseException | None = None
        try:
            response = self._inner.chat_completion(**kwargs)
            return response
        except Exception as exc:
            error = exc
            raise
        finally:
            usage = _last_usage_var.get() or TokenUsage()
            _last_usage_var.reset(token)
            try:
                kwargs_copy = deepcopy(kwargs)
            except Exception:
                kwargs_copy = dict(kwargs)
            fields: dict[str, object] = {
                "event": "llm.invocation",
                "conversation_id": current_conversation_id(),
                "method": "chat_completion",
                "model": _resolve_model(self._inner),
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "error_class": type(error).__name__ if error is not None else "",
                "usage": usage_to_dict(usage),
                "kwargs": _sanitise_payload(kwargs_copy, limit),
                "response": (
                    _sanitise_payload(_serialise_response(response), limit)
                    if response is not None
                    else None
                ),
            }
            _emit(fields)
