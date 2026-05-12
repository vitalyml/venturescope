"""Factory selecting between fake and real LLM clients."""

from __future__ import annotations

from dataclasses import dataclass

from venturescope.config import Settings
from venturescope.llm.client import LLMClient
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.logging_decorator import LoggingLLMClient
from venturescope.llm.openai_client import OpenAIClient


@dataclass(frozen=True)
class LLMOverrides:
    model: str | None = None
    timeout_s: float | None = None
    fake_llm: bool | None = None
    openai_api_key: str | None = None


def build_llm(
    settings: Settings,
    *,
    overrides: LLMOverrides | None = None,
) -> LLMClient:
    override_values = overrides or LLMOverrides()
    fake_llm = settings.fake_llm if override_values.fake_llm is None else override_values.fake_llm
    model = settings.openai_model if override_values.model is None else override_values.model
    timeout_s = (
        settings.openai_timeout_s
        if override_values.timeout_s is None
        else override_values.timeout_s
    )
    api_key = (
        settings.openai_api_key
        if override_values.openai_api_key is None
        else override_values.openai_api_key
    )

    if fake_llm:
        return LoggingLLMClient(
            FakeLLMClient.from_env(),
            max_payload_chars=settings.llm_log_max_payload_chars,
        )

    if api_key is None:
        raise RuntimeError("OPENAI_API_KEY is required when fake_llm is disabled.")

    return LoggingLLMClient(
        OpenAIClient(
            model=model,
            api_key=api_key,
            timeout=timeout_s,
        ),
        max_payload_chars=settings.llm_log_max_payload_chars,
    )
