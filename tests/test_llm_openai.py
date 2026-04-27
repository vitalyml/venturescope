"""Tests for LangChainOpenAIClient using injected fake chat models (no network)."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, cast

import pytest
from pydantic import BaseModel

from venturescope.llm import (
    LangChainOpenAIClient,
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
)

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI


class DummySchema(BaseModel):
    label: str


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeStructured:
    def __init__(self, result: Any, error: BaseException | None = None) -> None:
        self._result = result
        self._error = error
        self.invoke_calls: list[tuple[Any, dict[str, Any]]] = []

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        self.invoke_calls.append((messages, kwargs))
        if self._error is not None:
            raise self._error
        return self._result


class _FakeChatModel:
    def __init__(
        self,
        invoke_result: Any = None,
        invoke_error: BaseException | None = None,
        structured: _FakeStructured | None = None,
    ) -> None:
        self._invoke_result = invoke_result
        self._invoke_error = invoke_error
        self._structured = structured
        self.invoke_calls: list[tuple[Any, dict[str, Any]]] = []
        self.structured_calls: list[tuple[type, dict[str, Any]]] = []

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        self.invoke_calls.append((messages, kwargs))
        if self._invoke_error is not None:
            raise self._invoke_error
        return self._invoke_result

    def with_structured_output(self, schema: type, **kwargs: Any) -> _FakeStructured:
        assert self._structured is not None
        self.structured_calls.append((schema, kwargs))
        return self._structured


class _CustomTimeoutError(Exception):
    pass


def _make_client(chat: _FakeChatModel) -> LangChainOpenAIClient:
    return LangChainOpenAIClient(
        model="gpt-4o-mini",
        api_key="test-key",
        timeout=1.0,
        chat_model=cast("ChatOpenAI", cast(object, chat)),
    )


def test_method_signatures_match_plan() -> None:
    complete_sig = inspect.signature(LangChainOpenAIClient.complete)
    structured_sig = inspect.signature(LangChainOpenAIClient.structured)

    assert list(complete_sig.parameters) == ["self", "system", "user", "temperature"]
    assert complete_sig.parameters["temperature"].kind is inspect.Parameter.KEYWORD_ONLY
    assert complete_sig.parameters["temperature"].default == 0.2

    assert list(structured_sig.parameters) == [
        "self",
        "system",
        "user",
        "schema",
        "temperature",
    ]
    assert structured_sig.parameters["temperature"].kind is inspect.Parameter.KEYWORD_ONLY
    assert structured_sig.parameters["temperature"].default == 0.0


def test_builds() -> None:
    client = LangChainOpenAIClient(
        model="gpt-4o-mini",
        api_key=None,
        timeout=1.0,
    )

    assert client._chat_model is None
    assert client._model == "gpt-4o-mini"
    assert client._timeout == 1.0


def test_complete_returns_message_content_and_passes_temperature() -> None:
    chat = _FakeChatModel(invoke_result=_FakeMessage("hello"))
    client = _make_client(chat)

    result = client.complete("system text", "user text", temperature=0.7)

    assert result == "hello"
    assert len(chat.invoke_calls) == 1
    messages, kwargs = chat.invoke_calls[0]
    assert kwargs == {"temperature": 0.7}
    assert [getattr(m, "content", None) for m in messages] == [
        "system text",
        "user text",
    ]


def test_complete_returns_plain_string() -> None:
    chat = _FakeChatModel(invoke_result="plain")
    client = _make_client(chat)

    assert client.complete("s", "u") == "plain"


def test_complete_timeout_maps_to_llm_timeout() -> None:
    chat = _FakeChatModel(invoke_error=TimeoutError("slow"))
    client = _make_client(chat)

    with pytest.raises(LLMTimeoutError):
        client.complete("s", "u")


def test_complete_custom_timeout_by_name_maps_to_llm_timeout() -> None:
    chat = _FakeChatModel(invoke_error=_CustomTimeoutError("custom slow"))
    client = _make_client(chat)

    with pytest.raises(LLMTimeoutError):
        client.complete("s", "u")


def test_complete_generic_error_maps_to_llm_error() -> None:
    chat = _FakeChatModel(invoke_error=RuntimeError("boom"))
    client = _make_client(chat)

    with pytest.raises(LLMError) as info:
        client.complete("s", "u")
    assert not isinstance(info.value, LLMTimeoutError)
    assert not isinstance(info.value, LLMInvalidOutputError)


def test_structured_returns_validated_schema_and_passes_temperature() -> None:
    structured = _FakeStructured(result=DummySchema(label="ok"))
    chat = _FakeChatModel(structured=structured)
    client = _make_client(chat)

    result = client.structured("sys", "usr", DummySchema, temperature=0.5)

    assert isinstance(result, DummySchema)
    assert result.label == "ok"
    assert chat.structured_calls == [(DummySchema, {"method": "function_calling"})]
    assert len(structured.invoke_calls) == 1
    _, kwargs = structured.invoke_calls[0]
    assert kwargs == {"temperature": 0.5}


def test_structured_validates_dict_result() -> None:
    structured = _FakeStructured(result={"label": "ok"})
    chat = _FakeChatModel(structured=structured)
    client = _make_client(chat)

    assert client.structured("s", "u", DummySchema).label == "ok"


def test_structured_invalid_dict_raises_invalid_output() -> None:
    class StrictSchema(BaseModel):
        label: str
        required: int

    structured = _FakeStructured(result={"label": "ok"})
    chat = _FakeChatModel(structured=structured)
    client = _make_client(chat)

    with pytest.raises(LLMInvalidOutputError):
        client.structured("s", "u", StrictSchema)


def test_structured_timeout_maps_to_llm_timeout() -> None:
    structured = _FakeStructured(result=None, error=TimeoutError("slow"))
    chat = _FakeChatModel(structured=structured)
    client = _make_client(chat)

    with pytest.raises(LLMTimeoutError):
        client.structured("s", "u", DummySchema)


def test_structured_output_parser_exception_maps_to_invalid_output() -> None:
    class OutputParserException(Exception):
        pass

    structured = _FakeStructured(result=None, error=OutputParserException("bad"))
    chat = _FakeChatModel(structured=structured)
    client = _make_client(chat)

    with pytest.raises(LLMInvalidOutputError):
        client.structured("s", "u", DummySchema)


def test_structured_generic_error_maps_to_llm_error() -> None:
    structured = _FakeStructured(result=None, error=RuntimeError("boom"))
    chat = _FakeChatModel(structured=structured)
    client = _make_client(chat)

    with pytest.raises(LLMError) as info:
        client.structured("s", "u", DummySchema)
    assert not isinstance(info.value, LLMTimeoutError)
    assert not isinstance(info.value, LLMInvalidOutputError)
