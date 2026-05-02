"""Deterministic fake LLM client for tests and fake mode."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from venturescope.llm.errors import LLMInvalidOutputError
from venturescope.llm.tools import ToolParam, ToolTurnResult

T = TypeVar("T", bound=BaseModel)

TextKey = tuple[str, str]
StructuredKey = tuple[str, str]
StructuredValue = dict | BaseModel


class FakeLLMClient:
    """LLM client that replays scripted responses.

    Responses may be provided as:

    * a mapping keyed by a normalized ``(system_prefix, user_prefix)`` tuple, or
    * an iterable consumed in FIFO order when no matching key is found.

    Keys are matched by normalized prefix: both the scripted key and the
    incoming ``(system, user)`` pair are stripped and lowercased, and a key
    matches when its scripted parts are prefixes of the incoming strings.
    Use empty strings (e.g. ``("", "")``) to match anything on that side.
    """

    def __init__(
        self,
        text_responses: Iterable[str] | dict[TextKey, str] | None = None,
        structured_responses: (
            Iterable[StructuredValue] | dict[StructuredKey, StructuredValue] | None
        ) = None,
        chat_responses: Iterable[object] | None = None,
        tool_turn_responses: Iterable[ToolTurnResult] | None = None,
    ) -> None:
        self._text_queue: list[str]
        self._text_map: dict[TextKey, str]
        if isinstance(text_responses, dict):
            self._text_queue = []
            self._text_map = {_normalize_key(k): v for k, v in text_responses.items()}
        else:
            self._text_queue = list(text_responses or [])
            self._text_map = {}

        self._structured_queue: list[StructuredValue]
        self._structured_map: dict[StructuredKey, StructuredValue]
        if isinstance(structured_responses, dict):
            self._structured_queue = []
            self._structured_map = {_normalize_key(k): v for k, v in structured_responses.items()}
        else:
            self._structured_queue = list(structured_responses or [])
            self._structured_map = {}
        self._chat_queue = list(chat_responses or [])
        self._tool_turn_queue: list[ToolTurnResult] = list(tool_turn_responses or [])

    @classmethod
    def from_env(cls) -> FakeLLMClient:
        """Build an empty fake client for ``VENTURESCOPE_FAKE_LLM=1`` mode."""
        return cls()

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        _ = temperature
        key = _normalize_pair(system, user)
        matched = _match_key(key, self._text_map)
        if matched is not None:
            return self._text_map[matched]
        if self._text_queue:
            return self._text_queue.pop(0)
        raise LLMInvalidOutputError(
            "FakeLLMClient has no scripted text response for the given prompt."
        )

    def chat_completion(self, **kwargs: object) -> object:
        _ = kwargs
        if self._chat_queue:
            return self._chat_queue.pop(0)
        raise LLMInvalidOutputError("FakeLLMClient has no scripted chat completion response.")

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolParam],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ToolTurnResult:
        _ = messages, tools, temperature, max_tokens
        if self._tool_turn_queue:
            return self._tool_turn_queue.pop(0)
        raise LLMInvalidOutputError("FakeLLMClient has no scripted tool turn response.")

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        _ = temperature
        key = _normalize_pair(system, user)
        matched = _match_key(key, self._structured_map)
        if matched is not None:
            payload = self._structured_map[matched]
        elif self._structured_queue:
            payload = self._structured_queue.pop(0)
        else:
            raise LLMInvalidOutputError(
                "FakeLLMClient has no scripted structured response for the given prompt."
            )

        if isinstance(payload, schema):
            return payload

        if isinstance(payload, BaseModel):
            data = payload.model_dump()
        else:
            data = payload

        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            raise LLMInvalidOutputError(
                f"Fake structured response failed validation for {schema.__name__}: {exc}"
            ) from exc


def _normalize(text: str) -> str:
    return text.strip().lower()


def _normalize_pair(system: str, user: str) -> tuple[str, str]:
    return _normalize(system), _normalize(user)


def _normalize_key(key: tuple[str, str]) -> tuple[str, str]:
    system, user = key
    return _normalize(system), _normalize(user)


def _match_key(
    incoming: tuple[str, str],
    mapping: Mapping[tuple[str, str], object],
) -> tuple[str, str] | None:
    if not mapping:
        return None
    sys_in, usr_in = incoming
    for key in mapping:
        sys_k, usr_k = key
        sys_ok = sys_k == "" or sys_in.startswith(sys_k)
        usr_ok = usr_k == "" or usr_in.startswith(usr_k)
        if sys_ok and usr_ok:
            return key
    return None
