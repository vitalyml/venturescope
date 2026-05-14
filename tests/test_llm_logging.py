"""Tests for LLM logging helpers and the LoggingLLMClient decorator."""

from __future__ import annotations

import json
import logging
import sys
from types import ModuleType
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel

from venturescope.config import get_settings
from venturescope.llm.context import conversation_id_scope
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.logging_decorator import (
    _REDACTION_PATTERNS,
    LoggingLLMClient,
    TokenUsage,
    _extract_usage,
    _redact,
    _sanitise_payload,
    _truncate,
    usage_to_dict,
)
from venturescope.llm.tools import ToolCall, ToolParam, ToolTurnResult


def test_extract_usage_none() -> None:
    assert _extract_usage(None) == TokenUsage()


def test_extract_usage_full() -> None:
    response = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=8,
            total_tokens=20,
            prompt_tokens_details=SimpleNamespace(cached_tokens=3),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=5),
        )
    )

    assert _extract_usage(response) == TokenUsage(
        input=12,
        output=8,
        cached_input=3,
        reasoning=5,
        total=20,
    )


def test_extract_usage_missing_nested_details() -> None:
    response = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=4,
            completion_tokens=6,
            total_tokens=10,
        )
    )

    assert _extract_usage(response) == TokenUsage(input=4, output=6, total=10)


def test_extract_usage_malformed() -> None:
    class _Boom:
        @property
        def usage(self) -> object:
            raise RuntimeError("boom")

    assert _extract_usage(_Boom()) == TokenUsage()


def test_usage_to_dict_returns_all_keys() -> None:
    usage = TokenUsage(input=1, output=2, cached_input=3, reasoning=4, total=5)

    assert usage_to_dict(usage) == {
        "input": 1,
        "output": 2,
        "cached_input": 3,
        "reasoning": 4,
        "total": 5,
    }


def test_truncate_shortens_text_when_limit_is_positive() -> None:
    assert _truncate("abcdef", 3) == "abc...[truncated 3 chars]"


def test_truncate_leaves_text_unchanged_when_disabled() -> None:
    text = "abcdef"

    assert _truncate(text, 0) == text


def test_redact_masks_openai_and_bearer_tokens() -> None:
    text = "key sk-ABCdef0123456789XYZuvw token Bearer abc.DEF-123"

    assert _redact(text) == "key [REDACTED] token [REDACTED]"


def test_redaction_happens_before_truncation() -> None:
    text = "Bearer abcdefghijklmnopqrstuvwxyz0123456789 payload payload payload"

    result = _sanitise_payload(text, 12)
    result_text = cast(str, result)

    assert "Bearer abc" not in result_text
    assert "[REDACTED]" in result_text
    assert "[truncated" in result_text


def test_sanitise_payload_recurses_without_mutation() -> None:
    payload: dict[str, object] = {
        "top": "sk-ABCdef0123456789XYZuvw",
        "items": [
            {"auth": "Bearer token-123_abc"},
            ("ok", "nested sk-ZYXWVUTSRQPONMLKJIHGFEDCBA12345"),
            42,
        ],
    }

    sanitised = _sanitise_payload(payload, 0)

    assert payload["top"] == "sk-ABCdef0123456789XYZuvw"
    items = cast(list[object], payload["items"])
    first_item = cast(dict[str, object], items[0])

    assert first_item["auth"] == "Bearer token-123_abc"
    assert sanitised == {
        "top": "[REDACTED]",
        "items": [
            {"auth": "[REDACTED]"},
            ("ok", "nested [REDACTED]"),
            42,
        ],
    }


def test_redaction_patterns_cover_expected_secrets() -> None:
    assert any(pattern.pattern == r"sk-[A-Za-z0-9]{20,}" for pattern, _ in _REDACTION_PATTERNS)
    assert any(pattern.pattern == r"Bearer [A-Za-z0-9._-]+" for pattern, _ in _REDACTION_PATTERNS)


_LOGGER_NAME = "venturescope.llm.invocation"


def _install_bridge(loguru_caplog_bridge: Any) -> None:
    loguru_caplog_bridge(get_settings(), logger_name=_LOGGER_NAME)


def _invocation_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.getMessage() == "llm.invocation"]


def _extra(record: logging.LogRecord, field: str) -> Any:
    return getattr(record, field)


class _Echo(BaseModel):
    answer: str


class _ModelStub:
    def __init__(self, inner: Any, model: str = "fake-model") -> None:
        self._inner = inner
        self._model = model

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _FakeHttpOptions:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeGenerateContentConfig:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeTool:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeGoogleSearch:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeUrlContext:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeModels:
    def __init__(self, response: Any) -> None:
        self._response = response

    def generate_content(self, **kwargs: Any) -> Any:
        _ = kwargs
        return self._response


class _FakeGenaiClient:
    _next_response: Any = None

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.models = _FakeModels(type(self)._next_response)


def _install_fake_genai(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_types = ModuleType("google.genai.types")
    vars(fake_types).update(
        HttpOptions=_FakeHttpOptions,
        GenerateContentConfig=_FakeGenerateContentConfig,
        Tool=_FakeTool,
        GoogleSearch=_FakeGoogleSearch,
        UrlContext=_FakeUrlContext,
    )

    fake_genai = ModuleType("google.genai")
    vars(fake_genai).update(Client=_FakeGenaiClient, types=fake_types)

    fake_google = ModuleType("google")
    vars(fake_google).update(genai=fake_genai)

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)


def _make_candidate(*, text_parts: list[str] | None = None) -> SimpleNamespace:
    parts = [SimpleNamespace(text=t) for t in (text_parts or [])]
    return SimpleNamespace(
        content=SimpleNamespace(parts=parts),
        grounding_metadata=SimpleNamespace(grounding_chunks=[]),
        url_context_metadata=SimpleNamespace(url_metadata=[]),
    )


def _make_response(candidate: SimpleNamespace | None) -> SimpleNamespace:
    return SimpleNamespace(candidates=[candidate] if candidate is not None else [])


def _with_usage(
    response: SimpleNamespace,
    *,
    prompt: int,
    output: int,
    total: int,
    cached_input: int | None = None,
    reasoning: int | None = None,
) -> SimpleNamespace:
    response.usage_metadata = SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=output,
        total_token_count=total,
        cached_content_token_count=cached_input,
        thoughts_token_count=reasoning,
    )
    return response


def test_logging_complete_emits_record_with_conversation_id(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    _install_bridge(loguru_caplog_bridge)
    inner = _ModelStub(FakeLLMClient(text_responses=["hello back"]))
    client = LoggingLLMClient(inner, max_payload_chars=1000)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        with conversation_id_scope("conv-123"):
            result = client.complete("sys", "hi", temperature=0.5)

    assert result == "hello back"
    records = _invocation_records(caplog)
    assert len(records) == 1
    rec = records[0]
    assert _extra(rec, "method") == "complete"
    assert _extra(rec, "model") == "fake-model"
    assert _extra(rec, "conversation_id") == "conv-123"
    assert _extra(rec, "error_class") == ""
    assert _extra(rec, "response_text") == "hello back"
    assert _extra(rec, "temperature") == 0.5
    duration_ms = _extra(rec, "duration_ms")
    assert isinstance(duration_ms, int) and duration_ms >= 0
    usage = _extra(rec, "usage")
    assert (
        usage
        == {
            "input": None,
            "output": None,
            "cached_input": None,
            "reasoning": None,
            "total": 0,
        }
        or usage["total"] is None
    )


def test_logging_complete_uses_unknown_when_no_conversation_scope(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    _install_bridge(loguru_caplog_bridge)
    inner = FakeLLMClient(text_responses=["x"])
    client = LoggingLLMClient(inner, max_payload_chars=0)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        client.complete("sys", "user")

    records = _invocation_records(caplog)
    assert len(records) == 1
    assert _extra(records[0], "conversation_id") == "unknown"
    assert _extra(records[0], "model") == "unknown"


def test_logging_structured_logs_schema_name_and_json_response(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    _install_bridge(loguru_caplog_bridge)
    inner = _ModelStub(FakeLLMClient(structured_responses=[{"answer": "42"}]))
    client = LoggingLLMClient(inner, max_payload_chars=0)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        result = client.structured("sys", "ask", _Echo)

    assert result == _Echo(answer="42")
    records = _invocation_records(caplog)
    assert len(records) == 1
    rec = records[0]
    assert _extra(rec, "method") == "structured"
    assert _extra(rec, "model") == "fake-model"
    assert _extra(rec, "schema_name") == "_Echo"
    assert _extra(rec, "error_class") == ""
    assert json.loads(cast(str, _extra(rec, "response_text"))) == {"answer": "42"}


def test_logging_complete_with_tools_logs_tool_calls_and_count(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    _install_bridge(loguru_caplog_bridge)
    tool_call = ToolCall(id="call_1", name="lookup", arguments='{"q": "x"}')
    turn = ToolTurnResult(
        text="here",
        tool_calls=[tool_call],
        assistant_message={"role": "assistant", "content": "here"},
    )
    inner = _ModelStub(FakeLLMClient(tool_turn_responses=[turn]))
    client = LoggingLLMClient(inner, max_payload_chars=0)

    tools = [ToolParam(name="lookup", description="d", parameters={"type": "object"})]
    messages = [{"role": "user", "content": "hi"}]

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        result = client.complete_with_tools(messages, tools, temperature=0.1, max_tokens=128)

    assert result is turn
    records = _invocation_records(caplog)
    assert len(records) == 1
    rec = records[0]
    assert _extra(rec, "method") == "complete_with_tools"
    assert _extra(rec, "model") == "fake-model"
    assert _extra(rec, "error_class") == ""
    assert _extra(rec, "tools_count") == 1
    assert _extra(rec, "temperature") == 0.1
    assert _extra(rec, "max_tokens") == 128
    assert _extra(rec, "response_text") == "here"
    assert _extra(rec, "tool_calls") == [
        {"id": "call_1", "name": "lookup", "arguments": '{"q": "x"}'}
    ]


def test_logging_chat_completion_logs_kwargs_and_response(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    _install_bridge(loguru_caplog_bridge)
    raw_response = SimpleNamespace(id="resp-1", choices=[])
    inner = _ModelStub(FakeLLMClient(chat_responses=[raw_response]))
    client = LoggingLLMClient(inner, max_payload_chars=0)

    sent_messages = [{"role": "user", "content": "k"}]
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        result = client.chat_completion(model="gpt-x", messages=sent_messages)

    assert result is raw_response
    records = _invocation_records(caplog)
    assert len(records) == 1
    rec = records[0]
    assert _extra(rec, "method") == "chat_completion"
    assert _extra(rec, "model") == "fake-model"
    assert _extra(rec, "error_class") == ""
    kwargs_logged = cast(dict[str, Any], _extra(rec, "kwargs"))
    assert kwargs_logged["model"] == "gpt-x"
    assert kwargs_logged["messages"] == sent_messages
    assert _extra(rec, "response") is not None


def test_logging_failure_path_reraises_and_logs_error_class(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    _install_bridge(loguru_caplog_bridge)
    inner = FakeLLMClient()
    client = LoggingLLMClient(inner, max_payload_chars=0)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        with pytest.raises(Exception) as excinfo:
            client.complete("sys", "user")

    records = _invocation_records(caplog)
    assert len(records) == 1
    rec = records[0]
    assert _extra(rec, "method") == "complete"
    assert _extra(rec, "error_class") == type(excinfo.value).__name__
    assert _extra(rec, "response_text") is None


def test_logging_grounded_gemini_emits_non_null_usage(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    _install_bridge(loguru_caplog_bridge)
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    candidate = _make_candidate(text_parts=["grounded answer"])
    _FakeGenaiClient._next_response = _with_usage(
        _make_response(candidate),
        prompt=10,
        output=6,
        total=16,
        cached_input=1,
        reasoning=2,
    )

    from venturescope.llm.gemini_client import GeminiClient

    inner = _ModelStub(GeminiClient(model="gemini-2.0-flash"), model="gemini-2.0-flash")
    client = LoggingLLMClient(inner, max_payload_chars=1000)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        with conversation_id_scope("conv-gemini"):
            result = client.grounded_web_search("q", location="United States")

    assert result.text == "grounded answer"
    success_records = [
        r
        for r in caplog.records
        if getattr(r, "event", None) == "llm.invocation.success"
        and getattr(r, "method", None) == "grounded_web_search"
    ]
    assert len(success_records) == 1
    rec = success_records[0]
    assert _extra(rec, "model") == "gemini-2.0-flash"
    assert _extra(rec, "conversation_id") == "conv-gemini"
    assert _extra(rec, "usage") == {
        "input": 10,
        "output": 6,
        "cached_input": 1,
        "reasoning": 2,
        "total": 16,
    }
