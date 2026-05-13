"""LLM abstraction layer for VentureScope.

Exposes a provider-agnostic protocol (:class:`LLMClient`), an OpenAI
implementation (:class:`OpenAIClient`), a deterministic fake for tests
(:class:`FakeLLMClient`), a factory, and a typed error hierarchy.
"""

from venturescope.llm.client import LLMClient
from venturescope.llm.errors import (
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
)
from venturescope.llm.factory import LLMOverrides, build_llm
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.langchain_adapter import LLMClientChatModel
from venturescope.llm.openai_client import OpenAIClient
from venturescope.llm.tools import ToolCall, ToolParam, ToolTurnResult

__all__ = [
    "FakeLLMClient",
    "LLMClient",
    "LLMClientChatModel",
    "LLMError",
    "LLMInvalidOutputError",
    "LLMOverrides",
    "LLMTimeoutError",
    "OpenAIClient",
    "ToolCall",
    "ToolParam",
    "ToolTurnResult",
    "build_llm",
]
