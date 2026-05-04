"""Adapter from the conversation graph to the schema router dialog."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol, TypeVar

from loguru import logger
from pydantic import BaseModel

from venturescope.conversation.intake import OFF_TOPIC_REDIRECT_REPLY
from venturescope.llm.tools import ToolCall, ToolParam, ToolTurnResult
from venturescope.router import continue_router_dialog, start_router_dialog
from venturescope.router.models import (
    RouterResolution,
    RouterResult,
    RouterSession,
    RouterStepStatus,
)
from venturescope.schema.profiles import load_profile

PROFILE_CONFIRMATION_OPTIONS = ("Yes, use this profile", "No, choose another profile")
_AWAITING_CONFIRMATION = "_awaiting_confirmation"

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class RoutingResult:
    profile_name: str
    confidence: float | None
    rationale: str
    raw: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RouterTurn:
    routing_result: RoutingResult | None = None
    question_text: str | None = None
    question_options: tuple[str, ...] = ()
    session_payload: dict[str, Any] | None = None
    resolution: RouterResolution | None = None
    missing_fields: tuple[str, ...] = ()
    unresolved_reason: str | None = None
    raw: dict[str, Any] | None = None


class ConversationRouter(Protocol):
    def advance(
        self,
        user_text: str,
        session_payload: dict[str, Any] | None,
    ) -> RouterTurn:
        """Advance the router-owned profile-selection dialog."""
        ...


class SchemaDialogRouter:
    """Conversation-facing wrapper around ``venturescope.router``."""

    def __init__(self, *, client: Any | None = None) -> None:
        self._client = client

    def advance(
        self,
        user_text: str,
        session_payload: dict[str, Any] | None,
    ) -> RouterTurn:
        if session_payload and session_payload.get(_AWAITING_CONFIRMATION):
            return self._handle_confirmation(user_text, session_payload)

        if session_payload is None:
            session = start_router_dialog(user_text)
            step = continue_router_dialog(session, client=self._client)
        else:
            session = RouterSession.model_validate(session_payload)
            step = continue_router_dialog(session, user_text, client=self._client)

        if step.status == RouterStepStatus.ERROR:
            raise RuntimeError(step.error or "Router failed to select a profile.")

        if step.question is not None:
            return RouterTurn(
                question_text=step.question.text,
                question_options=tuple(option.label for option in step.question.options),
                session_payload=step.session.model_dump(mode="python"),
            )

        result = step.result
        if result is None:
            raise RuntimeError("Router returned no selected profile.")

        turn = _turn_from_result(result)
        if turn.routing_result is not None:
            return RouterTurn(
                question_text=_confirmation_question(turn.routing_result.profile_name),
                question_options=PROFILE_CONFIRMATION_OPTIONS,
                session_payload={
                    _AWAITING_CONFIRMATION: True,
                    "profile_name": turn.routing_result.profile_name,
                    "confidence": turn.routing_result.confidence,
                    "rationale": turn.routing_result.rationale,
                    "raw": turn.routing_result.raw,
                },
            )
        return turn

    def _handle_confirmation(self, user_text: str, session: dict[str, Any]) -> RouterTurn:
        answer = _profile_confirmation_answer(user_text)
        profile_name = session["profile_name"]

        if answer == "yes":
            return RouterTurn(
                routing_result=RoutingResult(
                    profile_name=profile_name,
                    confidence=session.get("confidence"),
                    rationale=session.get("rationale", ""),
                    raw=session.get("raw", {}),
                ),
                session_payload=None,
            )

        if answer == "no":
            return RouterTurn(
                question_text="Understood. Please describe the revenue model that fits better.",
                question_options=(),
                session_payload=None,
            )

        return RouterTurn(
            question_text=_confirmation_question(profile_name),
            question_options=PROFILE_CONFIRMATION_OPTIONS,
            session_payload=session,
        )


def _turn_from_result(result: RouterResult) -> RouterTurn:
    """Convert a completed router result into the conversation-facing contract."""
    raw = result.model_dump(mode="python")
    if result.resolution != RouterResolution.RESOLVED:
        return RouterTurn(
            routing_result=None,
            session_payload=None,
            resolution=result.resolution,
            missing_fields=tuple(result.missing_fields),
            unresolved_reason=result.reasoning,
            raw=raw,
        )

    if not result.selected_profiles:
        logger.warning("router.resolved_empty_profiles resolution={}", result.resolution.value)
        return RouterTurn(
            question_text=OFF_TOPIC_REDIRECT_REPLY,
            question_options=(),
            session_payload=None,
        )

    selected = result.selected_profiles[0]
    return RouterTurn(
        routing_result=RoutingResult(
            profile_name=selected.profile_name,
            confidence=selected.probability / 100.0,
            rationale=result.reasoning,
            raw=raw,
        ),
        session_payload=None,
        resolution=result.resolution,
        missing_fields=tuple(result.missing_fields),
        raw=raw,
    )


def _profile_confirmation_answer(text: str) -> str | None:
    normalized = " ".join(text.lower().replace(",", " ").replace(".", " ").split())
    if not normalized:
        return None
    yes_prefixes = ("yes", "yeah", "yep", "correct", "right", "agree", "ok", "okay", "use this")
    no_prefixes = ("no", "not", "wrong", "different", "choose another")
    if normalized.startswith(yes_prefixes):
        return "yes"
    if normalized.startswith(no_prefixes):
        return "no"
    return None


def _confirmation_question(profile_name: str) -> str:
    profile = load_profile(profile_name)
    display_name = profile.get("display_name") or profile.get("name") or profile_name
    return f'I think this is the "{display_name}" profile. Does that look right?'


class _RouterSettings(Protocol):
    fake_router_client: bool


def build_router(settings: _RouterSettings) -> ConversationRouter:
    client = _FakeRouterOpenAIClient() if settings.fake_router_client else None
    return SchemaDialogRouter(client=client)


class _FakeRouterOpenAIClient:
    """Fake LLM client for browser smoke tests.

    Implements the LLMClient protocol so it can be used directly by the router
    without an adapter.
    """

    def __init__(self, profile_name: str = "subscription_recurring") -> None:
        self.profile_name = profile_name
        self._call_index = 0

    def chat_completion(self, **kwargs: Any) -> Any:
        """Legacy raw-chat hook kept for the LLMClient protocol."""
        return self._create(**kwargs)

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        """Return positive evidence for fake routed smoke-test ideas."""
        _ = system, user, temperature
        return schema.model_validate(
            {
                "product_known": True,
                "monetization_known": True,
                "user_says_monetization_unknown": False,
                "user_says_no_monetization": False,
                "user_wants_to_stop": False,
                "missing_fields": [],
            }
        )

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolParam],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ToolTurnResult:
        response = self._create(messages=messages)
        message = response.choices[0].message
        text = (message.content or "").strip() if isinstance(message.content, str) else ""
        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments or "{}",
            )
            for tc in (message.tool_calls or [])
        ]
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in message.tool_calls
            ]
        return ToolTurnResult(text=text, tool_calls=tool_calls, assistant_message=assistant_msg)

    def _create(self, **kwargs: Any) -> Any:
        if kwargs.get("logprobs"):
            return _classifier_response(_label_for_profile(kwargs, self.profile_name))

        messages = kwargs.get("messages", [])
        if _has_classifier_tool_result(messages):
            return _agent_response(
                _tool_call(
                    "submit_final_answer",
                    {
                        "profiles": [self.profile_name],
                        "confidence": 85,
                        "reasoning": f"The idea fits {self.profile_name}.",
                    },
                    self._next_call_id(),
                )
            )

        profile_scores = [
            {
                "profile_name": profile_name,
                "score": 80 if profile_name == self.profile_name else 5,
            }
            for profile_name in (
                "marketplace_platform",
                "project_contract",
                "subscription_recurring",
                "transactional_retail",
                "unit_production",
            )
        ]
        return _agent_response(
            _tool_call(
                "classify",
                {
                    "idea": _latest_user_content(messages),
                    "context": "",
                    "profile_scores": profile_scores,
                    "reasoning": f"The idea fits {self.profile_name}.",
                },
                self._next_call_id(),
            )
        )

    def _next_call_id(self) -> str:
        self._call_index += 1
        return f"fake_router_call_{self._call_index}"


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> Any:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _agent_response(*tool_calls: Any) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=list(tool_calls)),
            )
        ]
    )


def _classifier_response(label: str) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                logprobs=SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            token=label,
                            logprob=0.0,
                            top_logprobs=[SimpleNamespace(token=label, logprob=0.0)],
                        )
                    ]
                )
            )
        ]
    )


def _label_for_profile(kwargs: dict[str, Any], profile_name: str) -> str:
    messages = kwargs.get("messages", [])
    system_text = "\n".join(
        str(message.get("content", ""))
        for message in messages
        if isinstance(message, dict) and message.get("role") == "system"
    )
    match = re.search(rf"^([A-Z])\s*=\s*{re.escape(profile_name)}$", system_text, re.MULTILINE)
    return match.group(1) if match else "A"


def _has_classifier_tool_result(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(message, dict)
        and message.get("role") == "tool"
        and "distribution" in str(message.get("content", ""))
        for message in messages
    )


def _latest_user_content(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content", "")
            return content if isinstance(content, str) else ""
    return ""


__all__ = [
    "ConversationRouter",
    "RouterTurn",
    "RoutingResult",
    "SchemaDialogRouter",
    "build_router",
]
