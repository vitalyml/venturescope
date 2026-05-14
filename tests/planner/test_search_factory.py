from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import pytest

from venturescope.llm.gemini_client import GeminiUnavailableError
from venturescope.planner import agent as planner_agent
from venturescope.planner.config import (
    SearchBackend,
    _validate_search_backend,
    get_planner_settings,
)
from venturescope.planner.search import GeminiBackedSearch, NoopSearch


@pytest.fixture(autouse=True)
def _reset_planner_settings_cache() -> Iterator[None]:
    get_planner_settings.cache_clear()
    yield
    get_planner_settings.cache_clear()


@pytest.fixture(autouse=True)
def _reset_search_alias_warning() -> Iterator[None]:
    planner_agent._search_backend_alias_warned = False
    yield
    planner_agent._search_backend_alias_warned = False


class _FakeGeminiSearch:
    last_kwargs: dict[str, Any] | None = None

    def __init__(self, **kwargs: Any) -> None:
        type(self).last_kwargs = dict(kwargs)


def _patch_gemini_builder(
    monkeypatch: pytest.MonkeyPatch,
    *,
    builder: Any,
) -> None:
    monkeypatch.setattr(planner_agent, "_build_gemini_search_llm", builder)


def test_factory_returns_gemini_backed_search_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_BACKEND", "gemini")
    _patch_gemini_builder(monkeypatch, builder=lambda **_: _FakeGeminiSearch())

    result = planner_agent._search()

    assert isinstance(result, GeminiBackedSearch)


def test_factory_accepts_deprecated_google_adk_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_BACKEND", "google_adk")
    _patch_gemini_builder(monkeypatch, builder=lambda **_: _FakeGeminiSearch())

    with pytest.warns(DeprecationWarning, match="google_adk is deprecated; use gemini"):
        result = planner_agent._search()

    assert isinstance(result, GeminiBackedSearch)


def test_factory_warns_only_once_for_deprecated_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_BACKEND", "google_adk")
    _patch_gemini_builder(monkeypatch, builder=lambda **_: _FakeGeminiSearch())

    with pytest.warns(DeprecationWarning):
        first = planner_agent._search()

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        second = planner_agent._search()

    assert len(record) == 0
    assert isinstance(first, GeminiBackedSearch)
    assert isinstance(second, GeminiBackedSearch)


def test_factory_falls_back_to_noop_when_gemini_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_BACKEND", "gemini")

    def _raise_unavailable(**_: Any) -> Any:
        raise GeminiUnavailableError("missing gemini")

    _patch_gemini_builder(monkeypatch, builder=_raise_unavailable)

    result = planner_agent._search()

    assert isinstance(result, NoopSearch)


def test_factory_passes_crawl_flag_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_BACKEND", "gemini")
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_ADK_CRAWL", "true")

    def _build_gemini_search_llm(*, model: str, api_keys: list[str] | None) -> _FakeGeminiSearch:
        assert model == "gemini-2.5-flash"
        assert api_keys is None
        return _FakeGeminiSearch()

    _patch_gemini_builder(monkeypatch, builder=_build_gemini_search_llm)

    result = planner_agent._search()

    assert isinstance(result, GeminiBackedSearch)
    assert result.crawl is True


def test_factory_passes_model_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_BACKEND", "gemini")
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_ADK_MODEL", "gemini-2.5-pro")

    def _build_gemini_search_llm(*, model: str, api_keys: list[str] | None) -> _FakeGeminiSearch:
        assert model == "gemini-2.5-pro"
        assert api_keys is None
        return _FakeGeminiSearch()

    _patch_gemini_builder(monkeypatch, builder=_build_gemini_search_llm)

    result = planner_agent._search()

    assert isinstance(result, GeminiBackedSearch)


def test_factory_passes_default_model_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VENTURESCOPE_PLANNER_SEARCH_BACKEND", "gemini")
    monkeypatch.delenv("VENTURESCOPE_PLANNER_SEARCH_ADK_MODEL", raising=False)

    def _build_gemini_search_llm(*, model: str, api_keys: list[str] | None) -> _FakeGeminiSearch:
        assert model == "gemini-2.5-flash"
        assert api_keys is None
        return _FakeGeminiSearch()

    _patch_gemini_builder(monkeypatch, builder=_build_gemini_search_llm)

    result = planner_agent._search()

    assert isinstance(result, GeminiBackedSearch)


def test_config_literal_includes_gemini_and_alias() -> None:
    assert "gemini" in SearchBackend.__args__  # type: ignore[attr-defined]
    assert "google_adk" in SearchBackend.__args__  # type: ignore[attr-defined]
    assert _validate_search_backend("gemini") == "gemini"
    assert _validate_search_backend("google_adk") == "google_adk"


def test_config_invalid_backend_rejected() -> None:
    with pytest.raises(ValueError):
        _validate_search_backend("not_a_backend")
