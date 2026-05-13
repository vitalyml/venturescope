"""Tests for application settings loading."""

from __future__ import annotations

import pytest

from venturescope.config import get_settings


def test_llm_log_max_payload_chars_defaults_to_50000(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VENTURESCOPE_LLM_LOG_MAX_PAYLOAD_CHARS", raising=False)
    monkeypatch.setenv("VENTURESCOPE_DATABASE_URL", "postgresql+psycopg://x/x")
    get_settings.cache_clear()
    try:
        assert get_settings().llm_log_max_payload_chars == 50_000
    finally:
        get_settings.cache_clear()


def test_llm_log_max_payload_chars_reads_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VENTURESCOPE_LLM_LOG_MAX_PAYLOAD_CHARS", "10")
    monkeypatch.setenv("VENTURESCOPE_DATABASE_URL", "postgresql+psycopg://x/x")
    get_settings.cache_clear()
    try:
        assert get_settings().llm_log_max_payload_chars == 10
    finally:
        get_settings.cache_clear()
