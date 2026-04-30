"""Tests for OpenAIClient using injected fake OpenAI clients (no network)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from venturescope.llm import (
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
    OpenAIChatCompletionAdapter,
    OpenAIClient,
)


class DummySchema(BaseModel):
    label: str


class _CustomTimeoutError(Exception):
    pass


# ── fake helpers ──────────────────────────────────────────────────────────────


class _FakeCompletions:
    def __init__(self, result: Any = None, error: BaseException | None = None) -> None:
        self._result = result
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._result


class _FakeBetaCompletions:
    def __init__(self, result: Any = None, error: BaseException | None = None) -> None:
        self._result = result
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._result


def _make_client(
    *,
    complete: _FakeCompletions | None = None,
    beta: _FakeBetaCompletions | None = None,
) -> tuple[OpenAIClient, _FakeCompletions, _FakeBetaCompletions]:
    c = complete or _FakeCompletions()
    b = beta or _FakeBetaCompletions()
    openai_client = SimpleNamespace(
        chat=SimpleNamespace(completions=c),
        beta=SimpleNamespace(chat=SimpleNamespace(completions=b)),
    )
    client = OpenAIClient(
        model="gpt-4o-mini", api_key="test-key", timeout=1.0, openai_client=openai_client
    )
    return client, c, b


# ── protocol ──────────────────────────────────────────────────────────────────


def test_method_signatures_match_plan() -> None:
    complete_sig = inspect.signature(OpenAIClient.complete)
    structured_sig = inspect.signature(OpenAIClient.structured)

    assert list(complete_sig.parameters) == ["self", "system", "user", "temperature"]
    assert complete_sig.parameters["temperature"].kind is inspect.Parameter.KEYWORD_ONLY
    assert complete_sig.parameters["temperature"].default == 0.2

    assert list(structured_sig.parameters) == ["self", "system", "user", "schema", "temperature"]
    assert structured_sig.parameters["temperature"].kind is inspect.Parameter.KEYWORD_ONLY
    assert structured_sig.parameters["temperature"].default == 0.0


def test_builds() -> None:
    client = OpenAIClient(model="gpt-4o-mini", api_key=None, timeout=1.0)
    assert client._openai_client is None
    assert client._model == "gpt-4o-mini"
    assert client._timeout == 1.0


# ── complete() ────────────────────────────────────────────────────────────────


def test_complete_returns_message_content_and_passes_temperature() -> None:
    fake = _FakeCompletions(
        result=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Paris"))])
    )
    client, completions, _ = _make_client(complete=fake)

    result = client.complete("system text", "user text", temperature=0.7)

    assert result == "Paris"
    assert completions.calls == [
        {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "system text"},
                {"role": "user", "content": "user text"},
            ],
            "temperature": 0.7,
        }
    ]


def test_complete_returns_empty_string_on_none_content() -> None:
    fake = _FakeCompletions(
        result=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])
    )
    client, _, _ = _make_client(complete=fake)
    assert client.complete("s", "u") == ""


def test_complete_timeout_maps_to_llm_timeout() -> None:
    client, _, _ = _make_client(complete=_FakeCompletions(error=TimeoutError("slow")))
    with pytest.raises(LLMTimeoutError):
        client.complete("s", "u")


def test_complete_custom_timeout_by_name_maps_to_llm_timeout() -> None:
    client, _, _ = _make_client(complete=_FakeCompletions(error=_CustomTimeoutError("slow")))
    with pytest.raises(LLMTimeoutError):
        client.complete("s", "u")


def test_complete_generic_error_maps_to_llm_error() -> None:
    client, _, _ = _make_client(complete=_FakeCompletions(error=RuntimeError("boom")))
    with pytest.raises(LLMError) as info:
        client.complete("s", "u")
    assert not isinstance(info.value, LLMTimeoutError)


# ── structured() ─────────────────────────────────────────────────────────────


def test_structured_returns_parsed_model_and_passes_temperature() -> None:
    parsed = DummySchema(label="ok")
    fake = _FakeBetaCompletions(
        result=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])
    )
    client, _, beta = _make_client(beta=fake)

    result = client.structured("sys", "usr", DummySchema, temperature=0.5)

    assert isinstance(result, DummySchema)
    assert result.label == "ok"
    assert beta.calls[0]["temperature"] == 0.5
    assert beta.calls[0]["response_format"] is DummySchema


def test_structured_none_parsed_raises_invalid_output() -> None:
    fake = _FakeBetaCompletions(
        result=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))])
    )
    client, _, _ = _make_client(beta=fake)
    with pytest.raises(LLMInvalidOutputError):
        client.structured("s", "u", DummySchema)


def test_structured_timeout_maps_to_llm_timeout() -> None:
    client, _, _ = _make_client(beta=_FakeBetaCompletions(error=TimeoutError("slow")))
    with pytest.raises(LLMTimeoutError):
        client.structured("s", "u", DummySchema)


def test_structured_generic_error_maps_to_llm_error() -> None:
    client, _, _ = _make_client(beta=_FakeBetaCompletions(error=RuntimeError("boom")))
    with pytest.raises(LLMError) as info:
        client.structured("s", "u", DummySchema)
    assert not isinstance(info.value, LLMTimeoutError)


# ── chat_completion() ─────────────────────────────────────────────────────────


def test_chat_completion_uses_injected_openai_client() -> None:
    fake = _FakeCompletions(result=SimpleNamespace(id="chatcmpl_test"))
    client, completions, _ = _make_client(complete=fake)

    result = client.chat_completion(
        model="gpt-5",
        messages=[{"role": "user", "content": "hi"}],
    )

    assert result.id == "chatcmpl_test"
    assert completions.calls[-1] == {
        "model": "gpt-5",
        "messages": [{"role": "user", "content": "hi"}],
    }


def test_chat_completion_generic_error_maps_to_llm_error() -> None:
    client, _, _ = _make_client(complete=_FakeCompletions(error=RuntimeError("boom")))
    with pytest.raises(LLMError):
        client.chat_completion(model="gpt-5", messages=[])


# ── OpenAIChatCompletionAdapter ───────────────────────────────────────────────


def test_openai_chat_completion_adapter_forwards_to_compatible_client() -> None:
    completions = _FakeCompletions(result=SimpleNamespace(id="adapter_test"))
    openai_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    adapter = OpenAIChatCompletionAdapter(openai_client)

    result = adapter.chat_completion(model="gpt-5", messages=[])

    assert result.id == "adapter_test"
