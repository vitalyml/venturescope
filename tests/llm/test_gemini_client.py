"""Offline unit tests for GeminiClient.

No real `google.genai` import: a minimal fake module is injected into
``sys.modules`` per-test. All retry/rotation behavior is validated through
observable side-effects (call counts, key-index changes, raised exceptions).
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from venturescope.llm.logging_decorator import TokenUsage, _last_usage_var


class _FakeHttpOptions:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeGenerateContentConfig:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeTool:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeGoogleSearch:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeUrlContext:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeModels:
    def __init__(self, response: Any) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._response, BaseException):
            raise self._response
        if callable(self._response):
            return self._response(**kwargs)
        return self._response


class _FakeGenaiClient:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.models = _FakeModels(_FakeGenaiClient._next_response)

    _next_response: Any = None


def _install_fake_genai(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Install a minimal fake ``google.genai`` module into ``sys.modules``."""
    fake_types = ModuleType("google.genai.types")
    vars(fake_types).update(
        HttpOptions=_FakeHttpOptions,
        GenerateContentConfig=_FakeGenerateContentConfig,
        Tool=_FakeTool,
        GoogleSearch=_FakeGoogleSearch,
        UrlContext=_FakeUrlContext,
    )

    fake_genai = ModuleType("google.genai")
    vars(fake_genai).update(Client=_FakeGenaiClient, types=fake_types)

    fake_google = ModuleType("google")
    vars(fake_google).update(genai=fake_genai)

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    return fake_genai


def _make_candidate(
    *,
    text_parts: list[str] | None = None,
    grounding_chunks: list[dict[str, Any]] | None = None,
    url_metadata: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    parts = [SimpleNamespace(text=t) for t in (text_parts or [])]
    chunks = []
    for chunk in grounding_chunks or []:
        web = SimpleNamespace(
            uri=chunk.get("uri"),
            title=chunk.get("title"),
        )
        chunks.append(SimpleNamespace(web=web))
    metadata = SimpleNamespace(grounding_chunks=chunks)
    url_meta_objs = [
        SimpleNamespace(
            retrieved_url=m.get("retrieved_url"),
            url_retrieval_status=m.get("url_retrieval_status", "URL_RETRIEVAL_STATUS_SUCCESS"),
        )
        for m in (url_metadata or [])
    ]
    url_ctx_metadata = SimpleNamespace(url_metadata=url_meta_objs)
    return SimpleNamespace(
        content=SimpleNamespace(parts=parts),
        grounding_metadata=metadata,
        url_context_metadata=url_ctx_metadata,
    )


def _make_response(candidate: SimpleNamespace | None) -> SimpleNamespace:
    return SimpleNamespace(candidates=[candidate] if candidate is not None else [])


def _with_usage(
    response: SimpleNamespace,
    *,
    prompt: int,
    output: int,
    total: int,
    cached_input: int | None = None,
    reasoning: int | None = None,
    use_response_token_count: bool = False,
) -> SimpleNamespace:
    usage = {
        "prompt_token_count": prompt,
        "total_token_count": total,
        "cached_content_token_count": cached_input,
        "thoughts_token_count": reasoning,
    }
    if use_response_token_count:
        usage["response_token_count"] = output
    else:
        usage["candidates_token_count"] = output
    response.usage_metadata = SimpleNamespace(**usage)
    return response


def test_module_import_does_not_load_google_genai(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing the module must not trigger the lazy ``google.genai`` import."""
    monkeypatch.delitem(sys.modules, "google", raising=False)
    monkeypatch.delitem(sys.modules, "google.genai", raising=False)
    monkeypatch.delitem(sys.modules, "google.genai.types", raising=False)
    monkeypatch.delitem(sys.modules, "venturescope.llm.gemini_client", raising=False)

    mod = importlib.import_module("venturescope.llm.gemini_client")
    assert mod is not None
    assert "google.genai" not in sys.modules
    assert "google" not in sys.modules


def test_empty_keys_raise_unavailable_without_sdk_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty key list short-circuits before the SDK import is attempted."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    for i in range(1, 33):
        monkeypatch.delenv(f"GOOGLE_API_KEY_FALLBACK_{i}", raising=False)

    from venturescope.llm.gemini_client import GeminiClient, GeminiUnavailableError

    with pytest.raises(GeminiUnavailableError, match="No API key configured"):
        GeminiClient(model="gemini-2.0-flash")


def test_env_driven_key_resolution_collects_main_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GOOGLE_API_KEY (comma-split) plus numbered fallbacks are collected in order."""
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-a, key-b ,key-a")  # duplicates dropped
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK_1", "key-c")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK_2", "key-d")
    # gap stops further collection
    monkeypatch.delenv("GOOGLE_API_KEY_FALLBACK_3", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK_4", "key-e")

    from venturescope.llm.gemini_client import GeminiClient

    client = GeminiClient(model="gemini-2.0-flash")
    assert client._api_keys == ["key-a", "key-b", "key-c", "key-d"]


def test_grounded_web_search_parses_text_and_grounding_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    candidate = _make_candidate(
        text_parts=["Hello ", "world."],
        grounding_chunks=[
            {"uri": "https://example.com/a", "title": "Example A"},
            {"uri": "https://example.com/b", "title": " "},  # blank title → None
        ],
    )
    _FakeGenaiClient._next_response = _make_response(candidate)

    from venturescope.llm.gemini_client import GeminiClient

    client = GeminiClient(model="gemini-2.0-flash")
    result = client.grounded_web_search("startup financing", location="USA")

    assert result.text == "Hello world."
    assert [(u.url, u.title) for u in result.grounding_urls] == [
        ("https://example.com/a", "Example A"),
        ("https://example.com/b", None),
    ]


def test_grounded_web_search_populates_token_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    candidate = _make_candidate(text_parts=["usage test"])
    _FakeGenaiClient._next_response = _with_usage(
        _make_response(candidate),
        prompt=11,
        output=7,
        total=18,
        cached_input=2,
        reasoning=3,
    )

    from venturescope.llm.gemini_client import GeminiClient

    token = _last_usage_var.set(None)
    try:
        client = GeminiClient(model="gemini-2.0-flash")
        result = client.grounded_web_search("usage query")
        assert result.text == "usage test"
        assert _last_usage_var.get() == TokenUsage(
            input=11,
            output=7,
            cached_input=2,
            reasoning=3,
            total=18,
        )
    finally:
        _last_usage_var.reset(token)


def test_grounded_web_search_empty_response_returns_empty_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    _FakeGenaiClient._next_response = _make_response(None)

    from venturescope.llm.gemini_client import GeminiClient

    client = GeminiClient(model="gemini-2.0-flash")
    result = client.grounded_web_search("anything")

    assert result.text == ""
    assert result.grounding_urls == []


def test_grounded_web_search_skips_chunks_with_missing_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    candidate = _make_candidate(
        text_parts=["text"],
        grounding_chunks=[
            {"uri": None, "title": "skipped"},
            {"uri": "  ", "title": "also skipped"},
            {"uri": "https://example.com/ok", "title": "ok"},
        ],
    )
    _FakeGenaiClient._next_response = _make_response(candidate)

    from venturescope.llm.gemini_client import GeminiClient

    client = GeminiClient(model="gemini-2.0-flash")
    result = client.grounded_web_search("q")

    assert [(u.url, u.title) for u in result.grounding_urls] == [
        ("https://example.com/ok", "ok"),
    ]


def test_extract_url_content_happy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    candidate = _make_candidate(
        text_parts=["Extracted body."],
        url_metadata=[
            {
                "retrieved_url": "https://example.com/page",
                "url_retrieval_status": "URL_RETRIEVAL_STATUS_SUCCESS",
            },
            {
                "retrieved_url": "https://example.com/extra",
                "url_retrieval_status": "URL_RETRIEVAL_STATUS_SUCCESS",
            },
            {
                "retrieved_url": "https://example.com/failed",
                "url_retrieval_status": "URL_RETRIEVAL_STATUS_FAILED",
            },
        ],
    )
    _FakeGenaiClient._next_response = _make_response(candidate)

    from venturescope.llm.gemini_client import GeminiClient

    client = GeminiClient(model="gemini-2.0-flash")
    result = client.extract_url_content("https://example.com/page", query="topic")

    assert result.text == "Extracted body."
    urls = [u.url for u in result.grounding_urls]
    # Input URL is always first; failed URL filtered out; duplicates de-duped.
    assert urls == ["https://example.com/page", "https://example.com/extra"]


def test_extract_url_content_populates_token_usage_from_response_token_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    candidate = _make_candidate(text_parts=["Extracted body."])
    _FakeGenaiClient._next_response = _with_usage(
        _make_response(candidate),
        prompt=13,
        output=5,
        total=18,
        use_response_token_count=True,
    )

    from venturescope.llm.gemini_client import GeminiClient

    token = _last_usage_var.set(None)
    try:
        client = GeminiClient(model="gemini-2.0-flash")
        result = client.extract_url_content("https://example.com/page")
        assert result.text == "Extracted body."
        assert _last_usage_var.get() == TokenUsage(input=13, output=5, total=18)
    finally:
        _last_usage_var.reset(token)


def test_extract_url_content_empty_text_returns_empty_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    candidate = _make_candidate(text_parts=["   ", ""])  # all blank → joined empty
    _FakeGenaiClient._next_response = _make_response(candidate)

    from venturescope.llm.gemini_client import GeminiClient

    client = GeminiClient(model="gemini-2.0-flash")
    result = client.extract_url_content("https://example.com/page")

    assert result.text == ""
    assert result.grounding_urls == []


def test_retry_rotates_key_on_auth_quota_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 429 error rotates to the next API key immediately."""
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1,key-2")

    from venturescope.llm.gemini_client import GeminiClient

    class Quota429(Exception):
        def __init__(self) -> None:
            super().__init__("quota exceeded")
            self.status_code = 429

    candidate = _make_candidate(
        text_parts=["ok"],
        grounding_chunks=[{"uri": "https://e.com/", "title": "t"}],
    )
    success = _make_response(candidate)
    error = Quota429()

    client = GeminiClient(model="gemini-2.0-flash", max_retries=3)
    assert client._key_index == 0

    call_counter = {"n": 0}

    def fake_build_client() -> Any:
        idx = client._key_index
        models = _FakeModels(error if call_counter["n"] == 0 else success)
        call_counter["n"] += 1
        return SimpleNamespace(models=models, _key_idx=idx)

    monkeypatch.setattr(client, "_build_client", fake_build_client)

    result = client.grounded_web_search("q")

    assert result.text == "ok"
    assert client._key_index == 1  # rotated from 0 → 1
    assert call_counter["n"] == 2


def test_non_retryable_error_is_raised_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plain ValueError is not retryable; it surfaces without rotation."""
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1,key-2")

    from venturescope.llm.gemini_client import GeminiClient

    client = GeminiClient(model="gemini-2.0-flash", max_retries=3)
    starting_index = client._key_index

    call_counter = {"n": 0}

    def fake_build_client() -> Any:
        call_counter["n"] += 1
        return SimpleNamespace(models=_FakeModels(ValueError("boom")))

    monkeypatch.setattr(client, "_build_client", fake_build_client)

    with pytest.raises(ValueError, match="boom"):
        client.grounded_web_search("q")

    assert call_counter["n"] == 1
    assert client._key_index == starting_index


def test_complete_raises_not_implemented(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    from venturescope.llm.gemini_client import GeminiClient

    client = GeminiClient(model="gemini-2.0-flash")
    with pytest.raises(NotImplementedError, match="grounding-only"):
        client.complete("sys", "user")


def test_structured_raises_not_implemented(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    from pydantic import BaseModel

    from venturescope.llm.gemini_client import GeminiClient

    class _S(BaseModel):
        x: int

    client = GeminiClient(model="gemini-2.0-flash")
    with pytest.raises(NotImplementedError, match="grounding-only"):
        client.structured("sys", "user", _S)


def test_complete_with_tools_raises_not_implemented(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_genai(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "key-1")

    from venturescope.llm.gemini_client import GeminiClient

    client = GeminiClient(model="gemini-2.0-flash")
    with pytest.raises(NotImplementedError, match="grounding-only"):
        client.complete_with_tools([], [])
