"""Gemini-backed grounding client."""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel

from venturescope.llm.client import GroundedResult, GroundingUrl
from venturescope.llm.logging_decorator import TokenUsage, _last_usage_var
from venturescope.llm.tools import ToolParam, ToolTurnResult

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

log = logging.getLogger(__name__)

_MAX_NUMBERED_FALLBACK_KEYS = 32
_TRANSIENT_RETRIES_PER_KEY = 1
_TRANSIENT_BACKOFF_S = 2.0
_GROUNDING_ONLY_MESSAGE = (
    "GeminiClient is grounding-only; use OpenAIClient for completion/structured calls."
)


class GeminiUnavailableError(RuntimeError):
    pass


class GeminiClient:
    """Gemini client for grounded search and URL-context requests."""

    def __init__(
        self,
        *,
        model: str,
        api_keys: list[str] | None = None,
        max_retries: int = 3,
        request_timeout: float | None = None,
    ) -> None:
        self._model: str = _validate_model(model)
        self._api_keys: list[str] = _resolve_api_keys(api_keys)
        self._max_retries: int = max(0, max_retries)
        self._request_timeout: float | None = request_timeout
        self._key_index: int = 0

        try:
            import google.genai as _genai  # type: ignore[import-untyped]
        except ImportError as exc:
            raise GeminiUnavailableError("google-genai not installed") from exc

        self._genai: Any = _genai

    @property
    def model(self) -> str:
        return self._model

    def _build_client(self) -> Any:
        kwargs: dict[str, Any] = {"api_key": self._api_keys[self._key_index]}
        if self._request_timeout is not None:
            kwargs["http_options"] = self._genai.types.HttpOptions(
                timeout=int(self._request_timeout * 1000)
            )
        return self._genai.Client(**kwargs)

    def _rotate_key(self) -> None:
        self._key_index = (self._key_index + 1) % len(self._api_keys)
        log.warning(
            "GeminiClient rotating API key",
            extra={
                "invocation_id": None,
                "attempt": None,
                "key_index": self._key_index,
                "error_class": None,
            },
        )

    def _with_retry(self, fn: Callable[[Any], R]) -> R:
        invocation_id = uuid.uuid4().hex[:12]
        attempt = 0
        same_key_transient_retries = 0

        while True:
            try:
                return fn(self._build_client())
            except Exception as exc:
                if not _is_retryable_error(exc):
                    log.warning(
                        "GeminiClient non-retryable error",
                        extra=_log_extra(invocation_id, attempt, self._key_index, exc),
                    )
                    raise

                log.warning(
                    "GeminiClient retryable error",
                    extra=_log_extra(invocation_id, attempt, self._key_index, exc),
                )
                if attempt >= self._max_retries:
                    raise
                attempt += 1

                if _is_google_auth_or_quota_error(exc):
                    self._rotate_key()
                    same_key_transient_retries = 0
                    continue

                if same_key_transient_retries < _TRANSIENT_RETRIES_PER_KEY:
                    same_key_transient_retries += 1
                    time.sleep(_TRANSIENT_BACKOFF_S)
                    continue

                self._rotate_key()
                same_key_transient_retries = _TRANSIENT_RETRIES_PER_KEY

    def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        raise NotImplementedError(_GROUNDING_ONLY_MESSAGE)

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        raise NotImplementedError(_GROUNDING_ONLY_MESSAGE)

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolParam],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ToolTurnResult:
        raise NotImplementedError(_GROUNDING_ONLY_MESSAGE)

    def grounded_web_search(
        self,
        query: str,
        *,
        location: str | None = None,
    ) -> GroundedResult:
        prompt = _grounded_search_prompt(query, location=location)

        def run(client: Any) -> Any:
            return client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=self._genai.types.GenerateContentConfig(
                    tools=[self._genai.types.Tool(google_search=self._genai.types.GoogleSearch())]
                ),
            )

        response = self._with_retry(run)
        _last_usage_var.set(_extract_usage(response))
        candidate = _first_candidate(response)
        if candidate is None:
            return GroundedResult(text="", grounding_urls=[])

        return GroundedResult(
            text=_candidate_concatenated_text(candidate).strip(),
            grounding_urls=_grounding_urls_from_candidate(candidate),
        )

    def extract_url_content(
        self,
        url: str,
        *,
        query: str | None = None,
    ) -> GroundedResult:
        prompt = _url_context_prompt(url=url, query=query)

        def run(client: Any) -> Any:
            return client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=self._genai.types.GenerateContentConfig(
                    tools=[self._genai.types.Tool(url_context=self._genai.types.UrlContext())]
                ),
            )

        response = self._with_retry(run)
        _last_usage_var.set(_extract_usage(response))
        candidate = _first_candidate(response)
        if candidate is None:
            return GroundedResult(text="", grounding_urls=[])

        text = _candidate_text(candidate)
        if not text:
            return GroundedResult(text="", grounding_urls=[])

        return GroundedResult(
            text=text,
            grounding_urls=_url_context_grounding_urls(candidate, input_url=url),
        )


def _validate_model(model: str) -> str:
    stripped = model.strip()
    if not stripped:
        raise ValueError("model must be a non-empty string")
    return stripped


_LOCATION_ALIASES = {
    "usa": "United States",
    "us": "United States",
    "u.s.": "United States",
    "u.s.a.": "United States",
    "uk": "United Kingdom",
}


def _canonical_location(location: str) -> str:
    stripped = location.strip()
    return _LOCATION_ALIASES.get(stripped.lower(), stripped)


def _grounded_search_prompt(query: str, *, location: str | None) -> str:
    location_prefix = f"Location: {_canonical_location(location)}\n" if location is not None else ""
    return (
        f"{location_prefix}Search the web for factual evidence relevant to this planner query.\n"
        f"Query: {query}\n"
        "Return a concise grounded synthesis and cite source URLs via grounding metadata."
    )


def _url_context_prompt(*, url: str, query: str | None) -> str:
    if query:
        return (
            "Extract concise factual content relevant to this query from the URL.\n"
            f"Query: {query}\n"
            f"URL: {url}\n"
            "Return only the extracted content, not a general summary."
        )
    return (
        "Extract concise factual content from the URL.\n"
        f"URL: {url}\n"
        "Return only the extracted content, not a general summary."
    )


def _first_candidate(response: Any) -> Any | None:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    return candidates[0]


def _extract_usage(response: object | None) -> TokenUsage:
    try:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return TokenUsage()

        prompt_tokens = getattr(usage, "prompt_token_count", None)
        completion_tokens = getattr(usage, "candidates_token_count", None)
        if completion_tokens is None:
            completion_tokens = getattr(usage, "response_token_count", None)
        total_tokens = getattr(usage, "total_token_count", None)
        cached_input = getattr(usage, "cached_content_token_count", None)
        reasoning = getattr(usage, "thoughts_token_count", None)

        return TokenUsage(
            input=prompt_tokens,
            output=completion_tokens,
            cached_input=cached_input,
            reasoning=reasoning,
            total=total_tokens,
        )
    except Exception:
        return TokenUsage()


def _candidate_text(candidate: Any) -> str:
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or []
    text_parts: list[str] = []
    for part in parts:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text.strip():
            text_parts.append(text.strip())
    return "\n".join(text_parts).strip()


def _candidate_concatenated_text(candidate: Any) -> str:
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or []
    text_parts: list[str] = []
    for part in parts:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text:
            text_parts.append(text)
    return "".join(text_parts)


def _grounding_urls_from_candidate(candidate: Any) -> list[GroundingUrl]:
    metadata = getattr(candidate, "grounding_metadata", None)
    urls: list[GroundingUrl] = []
    for chunk in getattr(metadata, "grounding_chunks", None) or []:
        web = getattr(chunk, "web", None)
        raw_url = getattr(web, "uri", None)
        if raw_url is None:
            continue
        url = str(raw_url).strip()
        if not url:
            continue
        raw_title = getattr(web, "title", None)
        title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None
        urls.append(GroundingUrl(url=url, title=title))
    return urls


def _url_context_grounding_urls(candidate: Any, *, input_url: str) -> list[GroundingUrl]:
    urls = [GroundingUrl(url=input_url, title="")]
    seen = {input_url}

    metadata = getattr(candidate, "url_context_metadata", None)
    for url_metadata in getattr(metadata, "url_metadata", None) or []:
        retrieved_url = (getattr(url_metadata, "retrieved_url", "") or "").strip()
        if not retrieved_url or retrieved_url in seen:
            continue
        status = str(getattr(url_metadata, "url_retrieval_status", "") or "")
        if status and "SUCCESS" not in status.upper():
            continue
        urls.append(GroundingUrl(url=retrieved_url, title=""))
        seen.add(retrieved_url)

    return urls


def _resolve_api_keys(api_keys: list[str] | None) -> list[str]:
    keys: list[str] = []

    def append_key(value: str) -> None:
        stripped = value.strip()
        if stripped and stripped not in keys:
            keys.append(stripped)

    if api_keys is not None:
        for key in api_keys:
            append_key(key)
        if not keys:
            raise GeminiUnavailableError("No API key configured")
        return keys

    for key in (os.getenv("GOOGLE_API_KEY") or "").split(","):
        append_key(key)

    for index in range(1, _MAX_NUMBERED_FALLBACK_KEYS + 1):
        value = os.getenv(f"GOOGLE_API_KEY_FALLBACK_{index}")
        if value is None or not value.strip():
            break
        append_key(value)

    if not keys:
        raise GeminiUnavailableError("No API key configured")
    return keys


_GOOGLE_AUTH_QUOTA_TOKENS = (
    "RESOURCE_EXHAUSTED",
    "ResourceExhausted",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "API key not valid",
    "API_KEY_INVALID",
    "quota",
    "Quota",
    "error-code-429",
)


def _is_google_auth_or_quota_error(exc: BaseException) -> bool:
    for attr in ("code", "status_code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and value in (401, 403, 429):
            return True
    class_names = " ".join(t.__name__ for t in type(exc).__mro__)
    text = f"{class_names}\n{exc!s}"
    if any(token in text for token in _GOOGLE_AUTH_QUOTA_TOKENS):
        return True
    return any(f" {code}" in text or text.startswith(str(code)) for code in (401, 403, 429))


_GOOGLE_TRANSIENT_TOKENS = (
    "UNAVAILABLE",
    "INTERNAL",
    "DEADLINE_EXCEEDED",
    "high demand",
    "Service Unavailable",
    "currently experiencing",
)


def _is_transient_unavailable(exc: BaseException) -> bool:
    for attr in ("code", "status_code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and 500 <= value < 600:
            return True
    text = str(exc)
    if any(token in text for token in _GOOGLE_TRANSIENT_TOKENS):
        return True
    return any(f" {code}" in text or text.startswith(str(code)) for code in (500, 502, 503, 504))


def _is_retryable_error(exc: BaseException) -> bool:
    return _is_google_auth_or_quota_error(exc) or _is_transient_unavailable(exc)


def _log_extra(
    invocation_id: str,
    attempt: int,
    key_index: int,
    exc: BaseException,
) -> dict[str, object]:
    return {
        "invocation_id": invocation_id,
        "attempt": attempt,
        "key_index": key_index,
        "error_class": type(exc).__name__,
    }
