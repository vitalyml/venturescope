"""LLM abstraction layer for VentureScope.

This package exposes a small, business-agnostic interface over language-model
clients. It provides a protocol (:class:`LLMClient`), a real LangChain/OpenAI
implementation (:class:`LangChainOpenAIClient`), a deterministic fake for tests
(:class:`FakeLLMClient`), a factory selecting between them, and a typed error
hierarchy.
"""

from venturescope.llm.client import LLMClient
from venturescope.llm.errors import (
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
)
from venturescope.llm.factory import build_llm
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.openai_client import LangChainOpenAIClient

__all__ = [
    "FakeLLMClient",
    "LangChainOpenAIClient",
    "LLMClient",
    "LLMError",
    "LLMInvalidOutputError",
    "LLMTimeoutError",
    "build_llm",
]
