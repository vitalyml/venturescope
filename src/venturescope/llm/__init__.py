"""LLM abstraction layer for VentureScope.

Exposes a provider-agnostic protocol (:class:`LLMClient`), an OpenAI
implementation (:class:`OpenAIClient`), a deterministic fake for tests
(:class:`FakeLLMClient`), a factory, and a typed error hierarchy.
"""

from venturescope.llm.client import ChatCompletionClient, LLMClient
from venturescope.llm.errors import (
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
)
from venturescope.llm.factory import LLMOverrides, build_llm
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.langchain_adapter import LLMClientChatModel
from venturescope.llm.openai_client import OpenAIChatCompletionAdapter, OpenAIClient
from venturescope.llm.tools import ToolCall, ToolParam, ToolTurnResult

__all__ = [
    "ChatCompletionClient",
    "FakeLLMClient",
    "LLMClient",
    "LLMClientChatModel",
    "LLMError",
    "LLMInvalidOutputError",
    "LLMOverrides",
    "LLMTimeoutError",
    "OpenAIClient",
    "OpenAIChatCompletionAdapter",
    "ToolCall",
    "ToolParam",
    "ToolTurnResult",
    "build_llm",
]
