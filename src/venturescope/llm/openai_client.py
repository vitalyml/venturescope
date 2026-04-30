"""LangChain/OpenAI-backed implementation of :class:`LLMClient`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, SecretStr, ValidationError

from venturescope.llm.errors import (
    LLMError,
    LLMInvalidOutputError,
    LLMTimeoutError,
)

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI

T = TypeVar("T", bound=BaseModel)


class LangChainOpenAIClient:
    """Thin adapter around ``langchain_openai.ChatOpenAI``.

    The underlying ``ChatOpenAI`` instance is built lazily on first use so
    that construction does not require network access or credentials; tests
    may also inject a pre-built chat model via ``chat_model``.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None,
        timeout: float,
        chat_model: ChatOpenAI | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._chat_model: ChatOpenAI | None = chat_model

    def _get_chat_model(self) -> ChatOpenAI:
        if self._chat_model is None:
            from langchain_openai import ChatOpenAI

            secret_key = SecretStr(self._api_key) if self._api_key is not None else None
            self._chat_model = ChatOpenAI(
                model=self._model,
                api_key=secret_key,
                timeout=self._timeout,
                temperature=0.0,
            )
        return self._chat_model

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        chat = self._get_chat_model()
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        try:
            response: Any = chat.invoke(messages, temperature=temperature)
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc)) from exc
        except Exception as exc:
            if _is_timeout(exc):
                raise LLMTimeoutError(str(exc)) from exc
            raise LLMError(str(exc)) from exc

        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        return str(content)

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        chat = self._get_chat_model()
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        try:
            structured = chat.with_structured_output(schema, method="function_calling")
            result: Any = structured.invoke(messages, temperature=temperature)
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc)) from exc
        except ValidationError as exc:
            raise LLMInvalidOutputError(
                f"Structured output failed validation for {schema.__name__}: {exc}"
            ) from exc
        except Exception as exc:
            if _is_timeout(exc):
                raise LLMTimeoutError(str(exc)) from exc
            if _is_output_parse_error(exc):
                raise LLMInvalidOutputError(str(exc)) from exc
            raise LLMError(str(exc)) from exc

        if isinstance(result, schema):
            return result

        try:
            return schema.model_validate(result)
        except ValidationError as exc:
            raise LLMInvalidOutputError(
                f"Structured output failed validation for {schema.__name__}: {exc}"
            ) from exc


def _is_timeout(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    return "timeout" in name


def _is_output_parse_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    return name in {"OutputParserException", "OutputParserError"}
