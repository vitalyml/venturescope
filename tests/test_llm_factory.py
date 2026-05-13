"""Tests for the LLM factory wrapper behavior."""

from __future__ import annotations

import dataclasses
import inspect
import logging
from types import SimpleNamespace
from typing import Any, cast

import pytest

from venturescope.config import Settings
from venturescope.llm import FakeLLMClient, LLMOverrides, OpenAIClient, build_llm
from venturescope.llm.logging_decorator import LoggingLLMClient


class _ChatCompletionsStub:
    def __init__(self, response: Any) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._response


def _settings(*, fake_llm: bool, api_key: str | None = None) -> Settings:
    return Settings(
        database_url="postgresql+psycopg://u:p@h/d",
        fake_llm=fake_llm,
        openai_api_key=api_key,
        llm_log_max_payload_chars=1234,
    )


def test_build_llm_signature_is_unchanged() -> None:
    sig = inspect.signature(build_llm)

    assert list(sig.parameters) == ["settings", "overrides"]
    assert sig.parameters["overrides"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.return_annotation is not inspect.Signature.empty


def test_llm_overrides_shape_is_unchanged() -> None:
    fields = dataclasses.fields(LLMOverrides)

    assert dataclasses.is_dataclass(LLMOverrides)
    dataclass_params = LLMOverrides.__dataclass_params__  # type: ignore[attr-defined]
    assert dataclass_params.frozen is True
    assert [field.name for field in fields] == ["model", "timeout_s", "fake_llm", "openai_api_key"]


def test_build_llm_default_fake_path_returns_logging_wrapper() -> None:
    client = build_llm(_settings(fake_llm=True))

    assert isinstance(client, LoggingLLMClient)
    assert isinstance(client._inner, FakeLLMClient)
    assert client._max == 1234


def test_build_llm_default_real_path_returns_logging_wrapper() -> None:
    settings = _settings(fake_llm=False, api_key="base-key")
    client = build_llm(settings)

    assert isinstance(client, LoggingLLMClient)
    assert isinstance(client._inner, OpenAIClient)
    assert client._max == 1234
    assert client._inner._model == settings.openai_model
    assert client._inner._timeout == settings.openai_timeout_s
    assert client._inner._api_key == "base-key"


def test_build_llm_override_can_force_fake_path_and_wrap_it() -> None:
    settings = _settings(fake_llm=False, api_key="base-key")
    client = build_llm(settings, overrides=LLMOverrides(fake_llm=True))

    assert isinstance(client, LoggingLLMClient)
    assert isinstance(client._inner, FakeLLMClient)


def test_build_llm_overrides_propagate_to_real_client() -> None:
    settings = _settings(fake_llm=False, api_key="base-key")
    client = build_llm(
        settings,
        overrides=LLMOverrides(model="planner-model", timeout_s=9.5, openai_api_key="override-key"),
    )

    assert isinstance(client, LoggingLLMClient)
    assert isinstance(client._inner, OpenAIClient)
    assert client._inner._model == "planner-model"
    assert client._inner._timeout == 9.5
    assert client._inner._api_key == "override-key"


def test_build_llm_planner_style_overrides_emit_one_log_record(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    settings = _settings(fake_llm=False, api_key="base-key")
    client = build_llm(
        settings,
        overrides=LLMOverrides(model="gpt-5.4", timeout_s=30.0),
    )
    inner = cast(LoggingLLMClient, client)._inner
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="planner reply"))],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )
    stub = SimpleNamespace(chat=SimpleNamespace(completions=_ChatCompletionsStub(response)))
    inner._openai_client = stub

    loguru_caplog_bridge(settings, logger_name="venturescope.llm.invocation")
    with caplog.at_level(logging.INFO, logger="venturescope.llm.invocation"):
        result = client.complete("sys", "user")

    assert result == "planner reply"
    records = [record for record in caplog.records if record.getMessage() == "llm.invocation"]
    assert len(records) == 1
    assert inner._openai_client.chat.completions.calls[0]["model"] == "gpt-5.4"
    assert inner._openai_client.chat.completions.calls[0]["temperature"] == 0.2
