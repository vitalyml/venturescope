"""Factory selecting between fake and real LLM clients."""

from __future__ import annotations

from venturescope.config import Settings
from venturescope.llm.client import LLMClient
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.openai_client import LangChainOpenAIClient


def build_llm(settings: Settings) -> LLMClient:
    if settings.fake_llm:
        return FakeLLMClient.from_env()

    api_key = settings.require_openai_api_key()
    return LangChainOpenAIClient(
        model=settings.openai_model,
        api_key=api_key,
        timeout=settings.openai_timeout_s,
    )
