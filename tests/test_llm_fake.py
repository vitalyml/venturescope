"""Tests for FakeLLMClient and the build_llm factory in fake mode."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from pydantic import BaseModel

from venturescope.config import Settings
from venturescope.llm import (
    FakeLLMClient,
    LLMClient,
    LLMInvalidOutputError,
    LLMOverrides,
    OpenAIClient,
    ToolCall,
    ToolParam,
    ToolTurnResult,
    build_llm,
)
from venturescope.llm.logging_decorator import LoggingLLMClient


class DummySchema(BaseModel):
    name: str
    value: int


def test_protocol_signatures_match_plan() -> None:
    chat_completion_sig = inspect.signature(LLMClient.chat_completion)
    complete_sig = inspect.signature(LLMClient.complete)
    structured_sig = inspect.signature(LLMClient.structured)
    tools_sig = inspect.signature(LLMClient.complete_with_tools)

    assert list(chat_completion_sig.parameters) == ["self", "kwargs"]
    assert chat_completion_sig.parameters["kwargs"].kind is inspect.Parameter.VAR_KEYWORD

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

    assert list(tools_sig.parameters) == [
        "self",
        "messages",
        "tools",
        "temperature",
        "max_tokens",
    ]
    assert tools_sig.parameters["temperature"].kind is inspect.Parameter.KEYWORD_ONLY
    assert tools_sig.parameters["temperature"].default is None
    assert tools_sig.parameters["max_tokens"].kind is inspect.Parameter.KEYWORD_ONLY
    assert tools_sig.parameters["max_tokens"].default is None


def test_fake_client_returns_scripted_text_in_queue_order() -> None:
    client = FakeLLMClient(text_responses=["first", "second"])

    assert client.complete("sys", "hello") == "first"
    assert client.complete("sys", "again") == "second"


def test_fake_client_text_mapping_by_prefix() -> None:
    client = FakeLLMClient(
        text_responses={
            ("classify", "idea:"): "cls-response",
            ("", "greet"): "hi-response",
        }
    )

    assert client.complete("Classify role", "idea: fitness app") == "cls-response"
    assert client.complete("anything", "GREET please") == "hi-response"


def test_fake_client_raises_when_text_exhausted() -> None:
    client = FakeLLMClient()

    with pytest.raises(LLMInvalidOutputError):
        client.complete("sys", "user")


def test_fake_client_structured_from_dict_queue() -> None:
    client = FakeLLMClient(structured_responses=[{"name": "alpha", "value": 1}])

    result = client.structured("sys", "user", DummySchema)

    assert isinstance(result, DummySchema)
    assert result.name == "alpha"
    assert result.value == 1


def test_fake_client_structured_from_model_instance() -> None:
    payload = DummySchema(name="beta", value=2)
    client = FakeLLMClient(structured_responses=[payload])

    result = client.structured("sys", "user", DummySchema)

    assert result == payload


def test_fake_client_structured_mapping_by_prefix() -> None:
    mapping: dict[tuple[str, str], dict[Any, Any] | BaseModel] = {
        ("extract", "business:"): {"name": "mapped", "value": 7},
    }
    client = FakeLLMClient(structured_responses=mapping)

    result = client.structured("Extract schema", "business: TechCorp Inc.", DummySchema)

    assert result == DummySchema(name="mapped", value=7)


def test_fake_client_structured_invalid_payload_raises() -> None:
    client = FakeLLMClient(
        structured_responses=[{"name": "gamma", "value": "not-an-int"}],
    )

    with pytest.raises(LLMInvalidOutputError):
        client.structured("sys", "user", DummySchema)


def test_fake_client_structured_exhausted_raises() -> None:
    client = FakeLLMClient()

    with pytest.raises(LLMInvalidOutputError):
        client.structured("sys", "user", DummySchema)


def test_fake_client_structured_round_trip_preserves_values() -> None:
    original = DummySchema(name="delta", value=42)
    client = FakeLLMClient(structured_responses=[original.model_dump()])

    result = client.structured("sys", "user", DummySchema)

    assert result.model_dump() == original.model_dump()


def test_fake_client_accepts_keyword_temperature() -> None:
    client = FakeLLMClient(text_responses=["ok"])

    assert client.complete("s", "u", temperature=0.7) == "ok"


def test_fake_client_returns_scripted_chat_completion() -> None:
    client = FakeLLMClient(chat_responses=[{"id": "chatcmpl_test"}])

    assert client.chat_completion(model="gpt-5", messages=[]) == {"id": "chatcmpl_test"}


def test_fake_client_chat_completion_exhausted_raises() -> None:
    client = FakeLLMClient()

    with pytest.raises(LLMInvalidOutputError):
        client.chat_completion(model="gpt-5", messages=[])


def test_fake_client_returns_scripted_tool_turn() -> None:
    tool = ToolParam(
        name="ask_user",
        description="Ask",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    turn = ToolTurnResult(
        text="",
        tool_calls=[ToolCall(id="c1", name="ask_user", arguments='{"question": "hi"}')],
        assistant_message={"role": "assistant", "content": None},
    )
    client = FakeLLMClient(tool_turn_responses=[turn])

    result = client.complete_with_tools([], [tool])

    assert result is turn
    assert result.tool_calls[0].name == "ask_user"
    assert result.tool_calls[0].parsed_arguments() == {"question": "hi"}


def test_fake_client_tool_turn_exhausted_raises() -> None:
    client = FakeLLMClient()

    with pytest.raises(LLMInvalidOutputError):
        client.complete_with_tools([], [])


def test_build_llm_returns_fake_when_enabled() -> None:
    settings = Settings(
        database_url="postgresql+psycopg://u:p@h/d",
        fake_llm=True,
    )

    client = build_llm(settings)

    assert isinstance(client, LoggingLLMClient)
    assert isinstance(client._inner, FakeLLMClient)


def test_build_llm_override_can_enable_fake_without_api_key() -> None:
    settings = Settings(
        database_url="postgresql+psycopg://u:p@h/d",
        fake_llm=False,
    )

    client = build_llm(settings, overrides=LLMOverrides(fake_llm=True))

    assert isinstance(client, LoggingLLMClient)
    assert isinstance(client._inner, FakeLLMClient)


def test_build_llm_applies_model_and_timeout_overrides() -> None:
    settings = Settings(
        database_url="postgresql+psycopg://u:p@h/d",
        fake_llm=False,
        openai_api_key="test-key",
        openai_model="gpt-base",
        openai_timeout_s=3.0,
    )

    client = build_llm(
        settings,
        overrides=LLMOverrides(model="gpt-planner", timeout_s=9.5),
    )

    assert isinstance(client, LoggingLLMClient)
    inner = client._inner
    assert isinstance(inner, OpenAIClient)
    assert inner._model == "gpt-planner"
    assert inner._timeout == 9.5


def test_fake_client_from_env_builds_empty_instance() -> None:
    client = FakeLLMClient.from_env()

    assert isinstance(client, FakeLLMClient)
    with pytest.raises(LLMInvalidOutputError):
        client.complete("s", "u")
