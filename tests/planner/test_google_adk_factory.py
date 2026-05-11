from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from venturescope.planner import agent as planner_agent
from venturescope.planner.config import (
    SearchBackend,
    _validate_search_backend,
    get_planner_settings,
)
from venturescope.planner.search import (
    GoogleAdkAuthError,
    GoogleGenaiAuthError,
    NoopSearch,
)


@pytest.fixture(autouse=True)
def _reset_planner_settings_cache() -> Iterator[None]:
    get_planner_settings.cache_clear()
    yield
    get_planner_settings.cache_clear()


class _FakeAdkSearch:
    last_kwargs: dict[str, Any] | None = None

    def __init__(self, **kwargs: Any) -> None:
        type(self).last_kwargs = dict(kwargs)
        self.model = kwargs.get("model")
        self.crawl = kwargs.get("crawl")


class _FakeGenaiSearch:
    last_kwargs: dict[str, Any] | None = None

    def __init__(self, **kwargs: Any) -> None:
        type(self).last_kwargs = dict(kwargs)
        self.model = kwargs.get("model")
        self.crawl = kwargs.get("crawl")


@pytest.fixture
def use_google_adk_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_BACKEND", "google_adk")


@pytest.fixture
def reset_fake_call_log() -> Iterator[None]:
    _FakeAdkSearch.last_kwargs = None
    _FakeGenaiSearch.last_kwargs = None
    yield
    _FakeAdkSearch.last_kwargs = None
    _FakeGenaiSearch.last_kwargs = None


def _patch_backends(
    monkeypatch: pytest.MonkeyPatch,
    *,
    adk: Any,
    genai: Any,
) -> None:
    monkeypatch.setattr(planner_agent, "GoogleAdkSearch", adk)
    monkeypatch.setattr(planner_agent, "GoogleGenaiSearch", genai)


def test_factory_returns_google_adk_search_when_configured(
    monkeypatch: pytest.MonkeyPatch,
    use_google_adk_backend: None,
    reset_fake_call_log: None,
) -> None:
    _patch_backends(monkeypatch, adk=_FakeAdkSearch, genai=_FakeGenaiSearch)

    result = planner_agent._search()

    assert isinstance(result, _FakeAdkSearch)
    assert _FakeGenaiSearch.last_kwargs is None


def test_factory_falls_back_to_genai_when_adk_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    use_google_adk_backend: None,
    reset_fake_call_log: None,
) -> None:
    def _raise_adk(**_: Any) -> Any:
        raise GoogleAdkAuthError("adk-missing")

    _patch_backends(monkeypatch, adk=_raise_adk, genai=_FakeGenaiSearch)

    result = planner_agent._search()

    assert isinstance(result, _FakeGenaiSearch)


def test_factory_falls_back_to_noop_when_both_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    use_google_adk_backend: None,
    reset_fake_call_log: None,
) -> None:
    def _raise_adk(**_: Any) -> Any:
        raise GoogleAdkAuthError("adk-missing")

    def _raise_genai(**_: Any) -> Any:
        raise GoogleGenaiAuthError("genai-missing")

    _patch_backends(monkeypatch, adk=_raise_adk, genai=_raise_genai)

    result = planner_agent._search()

    assert isinstance(result, NoopSearch)


def test_factory_passes_crawl_flag_from_settings(
    monkeypatch: pytest.MonkeyPatch,
    use_google_adk_backend: None,
    reset_fake_call_log: None,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_ADK_CRAWL", "true")
    _patch_backends(monkeypatch, adk=_FakeAdkSearch, genai=_FakeGenaiSearch)

    result = planner_agent._search()

    assert isinstance(result, _FakeAdkSearch)
    assert _FakeAdkSearch.last_kwargs is not None
    assert _FakeAdkSearch.last_kwargs["crawl"] is True


def test_factory_passes_model_from_settings(
    monkeypatch: pytest.MonkeyPatch,
    use_google_adk_backend: None,
    reset_fake_call_log: None,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_ADK_MODEL", "gemini-2.5-pro")

    # Happy path: ADK constructed with the configured model.
    _patch_backends(monkeypatch, adk=_FakeAdkSearch, genai=_FakeGenaiSearch)
    result = planner_agent._search()

    assert isinstance(result, _FakeAdkSearch)
    assert _FakeAdkSearch.last_kwargs is not None
    assert _FakeAdkSearch.last_kwargs["model"] == "gemini-2.5-pro"

    # Fallback path: the same model string must propagate to GoogleGenaiSearch
    # when ADK construction fails.
    _FakeAdkSearch.last_kwargs = None
    _FakeGenaiSearch.last_kwargs = None

    def _raise_adk(**_: Any) -> Any:
        raise GoogleAdkAuthError("adk-missing")

    _patch_backends(monkeypatch, adk=_raise_adk, genai=_FakeGenaiSearch)
    result = planner_agent._search()

    assert isinstance(result, _FakeGenaiSearch)
    assert _FakeGenaiSearch.last_kwargs is not None
    assert _FakeGenaiSearch.last_kwargs["model"] == "gemini-2.5-pro"


def test_factory_passes_default_model_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
    use_google_adk_backend: None,
    reset_fake_call_log: None,
) -> None:
    monkeypatch.delenv("VENTURESCOPE_PLANNER_SEARCH_ADK_MODEL", raising=False)
    _patch_backends(monkeypatch, adk=_FakeAdkSearch, genai=_FakeGenaiSearch)

    result = planner_agent._search()

    assert isinstance(result, _FakeAdkSearch)
    assert _FakeAdkSearch.last_kwargs is not None
    assert _FakeAdkSearch.last_kwargs["model"] == "gemini-2.5-flash"


def test_config_literal_includes_google_adk() -> None:
    assert "google_adk" in SearchBackend.__args__  # type: ignore[attr-defined]
    assert _validate_search_backend("google_adk") == "google_adk"


def test_config_invalid_backend_rejected() -> None:
    with pytest.raises(ValueError):
        _validate_search_backend("not_a_backend")
