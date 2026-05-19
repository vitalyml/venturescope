"""Deterministic fake LLM client for tests and fake mode."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, TypeVar, cast

from pydantic import BaseModel, ValidationError

from venturescope.llm.client import GroundedResult
from venturescope.llm.errors import LLMInvalidOutputError
from venturescope.llm.logging_decorator import TokenUsage, _last_usage_var
from venturescope.llm.tools import ToolParam, ToolTurnResult

T = TypeVar("T", bound=BaseModel)

TextKey = tuple[str, str]
StructuredKey = tuple[str, str]
StructuredValue = dict[str, Any] | BaseModel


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
        grounded_responses: Iterable[GroundedResult] | None = None,
        url_responses: dict[str, GroundedResult] | None = None,
    ) -> None:
        self._text_queue: list[str]
        self._text_map: dict[TextKey, str]
        if isinstance(text_responses, dict):
            text_items = cast(dict[TextKey, str], text_responses)
            self._text_queue = []
            self._text_map = {_normalize_key(k): v for k, v in text_items.items()}
        else:
            self._text_queue = list(text_responses or [])
            self._text_map = {}

        self._structured_queue: list[StructuredValue]
        self._structured_map: dict[StructuredKey, StructuredValue]
        if isinstance(structured_responses, dict):
            structured_items = cast(dict[StructuredKey, StructuredValue], structured_responses)
            self._structured_queue = []
            self._structured_map = {_normalize_key(k): v for k, v in structured_items.items()}
        else:
            self._structured_queue = list(structured_responses or [])
            self._structured_map = {}
        self._chat_queue: list[object] = list(chat_responses or [])
        self._tool_turn_queue: list[ToolTurnResult] = list(tool_turn_responses or [])
        self.grounded_queue: list[GroundedResult] = list(grounded_responses or [])
        self.url_queue: dict[str, GroundedResult] = dict(url_responses or {})

    @classmethod
    def from_env(cls) -> FakeLLMClient:
        """Build a fake client for ``VENTURESCOPE_FAKE_LLM=1`` runtime mode.

        Returns a content-aware fake (``_RuntimeFakeLLMClient``) that mirrors
        the planner plan's minimum runtime script — ask about
        ``revenue_streams[0].price_per_unit``, capture scripted evidence,
        finish — but dispatches per-call by inspecting the prompt rather than
        a shared FIFO queue. This keeps a single cached client deterministic
        across many fresh conversations in one Streamlit process.
        """
        return _RuntimeFakeLLMClient()

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        _ = temperature
        key = _normalize_pair(system, user)
        matched = _match_key(key, self._text_map)
        if matched is not None:
            _last_usage_var.set(TokenUsage())
            return self._text_map[matched]
        if self._text_queue:
            _last_usage_var.set(TokenUsage())
            return self._text_queue.pop(0)
        raise LLMInvalidOutputError(
            "FakeLLMClient has no scripted text response for the given prompt."
        )

    def chat_completion(self, **kwargs: object) -> object:
        _ = kwargs
        if self._chat_queue:
            response = self._chat_queue.pop(0)
            _last_usage_var.set(TokenUsage())
            return response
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
            result = self._tool_turn_queue.pop(0)
            _last_usage_var.set(TokenUsage())
            return result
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
            payload = self._pop_matching_or_first(schema)
        else:
            raise LLMInvalidOutputError(
                "FakeLLMClient has no scripted structured response for the given prompt."
            )

        if isinstance(payload, schema):
            _last_usage_var.set(TokenUsage())
            return payload

        if isinstance(payload, BaseModel):
            data = payload.model_dump()
        else:
            data = payload

        try:
            validated = schema.model_validate(data)
        except ValidationError as exc:
            raise LLMInvalidOutputError(
                f"Fake structured response failed validation for {schema.__name__}: {exc}"
            ) from exc
        _last_usage_var.set(TokenUsage())
        return validated

    def grounded_web_search(
        self,
        query: str,
        *,
        location: str | None = None,
    ) -> GroundedResult:
        _ = query, location
        if self.grounded_queue:
            result = self.grounded_queue.pop(0)
            _last_usage_var.set(TokenUsage())
            return result
        raise AssertionError(
            f"FakeLLMClient.grounded_web_search called without scripted response (query={query!r})"
        )

    def extract_url_content(
        self,
        url: str,
        *,
        query: str | None = None,
    ) -> GroundedResult:
        _ = query
        if url in self.url_queue:
            result = self.url_queue.pop(url)
            _last_usage_var.set(TokenUsage())
            return result
        raise AssertionError(
            f"FakeLLMClient.extract_url_content called without scripted response (url={url!r})"
        )

    def _pop_matching_or_first(self, schema: type[BaseModel]) -> StructuredValue:
        """Pop the first queue item whose runtime type matches ``schema``.

        Falls back to popping the head of the queue if no item matches AND the
        head item is dict-shaped (and so could plausibly be coerced into the
        requested schema). When the only queued items are typed Pydantic models
        whose class differs from ``schema``, raise without consuming so the
        caller can recover (e.g. observe and retry) without losing the queued
        response that was meant for a later call.
        """
        for index, item in enumerate(self._structured_queue):
            if isinstance(item, schema):
                return self._structured_queue.pop(index)
        head = self._structured_queue[0]
        if not isinstance(head, BaseModel):
            return self._structured_queue.pop(0)
        raise LLMInvalidOutputError(
            "FakeLLMClient has no scripted structured response for the given prompt."
        )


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


class _RuntimeFakeLLMClient(FakeLLMClient):
    """Content-aware fake for ``VENTURESCOPE_FAKE_LLM=1`` runtime mode.

    Stateless across conversations: ``structured()`` inspects the prompt and
    requested schema to produce a deterministic response, so a single cached
    instance behaves correctly for many fresh conversations in one Streamlit
    process. Test-supplied ``FakeLLMClient(...)`` queues are unaffected.
    """

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        from venturescope.planner.schema import FieldEvidence, PlannerDecision

        if schema is PlannerDecision:
            if _price_per_unit_filled(user):
                payload: BaseModel = PlannerDecision(
                    action="finish",
                    reasoning="fake runtime: price_per_unit captured.",
                )
            else:
                payload = PlannerDecision(
                    action="ask_user",
                    target_field="revenue_streams[0].price_per_unit",
                    user_question="What is the price per unit?",
                    suggested_answers=["10", "25", "50"],
                    reasoning="fake runtime: ask user for price per unit.",
                )
            _last_usage_var.set(TokenUsage())
            return cast(T, payload)
        if schema is FieldEvidence:
            evidence = FieldEvidence(
                value=25.0,
                unit="USD",
                confidence="high",
                note="fake e2e answer",
            )
            _last_usage_var.set(TokenUsage())
            return cast(T, evidence)
        return super().structured(system, user, schema, temperature=temperature)

    def grounded_web_search(
        self,
        query: str,
        *,
        location: str | None = None,
    ) -> GroundedResult:
        _ = query, location
        _last_usage_var.set(TokenUsage())
        return GroundedResult(text="[fake grounded search disabled]", grounding_urls=[])

    def extract_url_content(
        self,
        url: str,
        *,
        query: str | None = None,
    ) -> GroundedResult:
        _ = url, query
        _last_usage_var.set(TokenUsage())
        return GroundedResult(text="[fake url extraction disabled]", grounding_urls=[])


def _price_per_unit_filled(user_prompt: str) -> bool:
    field = "revenue_streams[0].price_per_unit"
    if field not in user_prompt:
        return False
    field_idx = user_prompt.find(field)
    return "→ filled" in user_prompt[field_idx:]
