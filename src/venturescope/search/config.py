"""Search subagent configuration.

Source of truth for search behavior. Intentionally separate from
``planner/config.py`` because search lives at the top level and the
planner depends on it (not the other way around).

Overrides come from ``VENTURESCOPE_SEARCH_*`` env vars. UI-side
overrides (sidebar Settings tab) are layered on top via the
``SearchBudget`` parameter to ``search_field``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, field_validator

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_AGENT_MODEL = "gpt-5.4"
DEFAULT_WEAK_MODEL = "gpt-4o-mini"
DEFAULT_ADK_MODEL = "gemini-3.5-flash"
DEFAULT_MAX_TOOL_CALLS = 9
DEFAULT_MAX_PARALLEL_SEARCHES = 4
DEFAULT_TOP_K = 4
DEFAULT_LLM_TIMEOUT_S = 120.0
DEFAULT_CACHE_TTL_DAYS = 30
DEFAULT_MAX_TRANSIENT_RETRIES = 2
DEFAULT_TRANSIENT_RETRY_BACKOFF_S = 8
DEFAULT_LIGHTPANDA_BIN = "lightpanda"


class SearchSettings(BaseModel):
    """Search-owned configuration.

    All knobs that the search subagent reads come from here. The
    planner does not see this object; it passes ``SearchBudget``
    overrides (subset of these knobs) through the public API.
    """

    agent_model: str = DEFAULT_AGENT_MODEL
    """Strong LLM used for the agent loop and reduce step."""

    weak_model: str = DEFAULT_WEAK_MODEL
    """Weak LLM used for per-source map and FX conversion."""

    adk_model: str = DEFAULT_ADK_MODEL
    """Google ADK model used by ``GoogleAdkSearch`` for grounded search."""

    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    """Hard ceiling on agent tool calls per ``search_field`` invocation."""

    max_parallel_searches: int = DEFAULT_MAX_PARALLEL_SEARCHES
    """Max concurrent ``search_sub_metric`` calls within one agent turn."""

    top_k: int = DEFAULT_TOP_K
    """Number of grounded URLs to fetch + map per sub-search."""

    llm_timeout_s: float = DEFAULT_LLM_TIMEOUT_S
    """Timeout for individual LLM calls inside the agent."""

    cache_ttl_days: int = DEFAULT_CACHE_TTL_DAYS
    """Sub-search cache validity. Older rows are ignored on read."""

    enable_cache: bool = True
    """Set false to bypass the Postgres sub-search cache (used in tests)."""

    max_transient_retries: int = DEFAULT_MAX_TRANSIENT_RETRIES
    """Retries on OpenAI ``invalid_prompt`` 400 false-positives."""

    transient_retry_backoff_s: int = DEFAULT_TRANSIENT_RETRY_BACKOFF_S
    """Sleep between transient retries."""

    lightpanda_bin: str = DEFAULT_LIGHTPANDA_BIN
    """Path to the lightpanda binary used by the page-fetch step."""

    @field_validator("adk_model", "agent_model", "weak_model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        model = value.strip()
        if not model:
            raise ValueError("model id must be a non-empty string.")
        return model


def _as_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_search_settings() -> SearchSettings:
    _ = load_dotenv(_PROJECT_ROOT / ".env")
    return SearchSettings(
        agent_model=os.getenv("VENTURESCOPE_SEARCH_AGENT_MODEL", DEFAULT_AGENT_MODEL),
        weak_model=os.getenv("VENTURESCOPE_SEARCH_WEAK_MODEL", DEFAULT_WEAK_MODEL),
        adk_model=os.getenv("VENTURESCOPE_SEARCH_ADK_MODEL", DEFAULT_ADK_MODEL),
        max_tool_calls=int(
            os.getenv("VENTURESCOPE_SEARCH_MAX_TOOL_CALLS", str(DEFAULT_MAX_TOOL_CALLS))
        ),
        max_parallel_searches=int(
            os.getenv(
                "VENTURESCOPE_SEARCH_MAX_PARALLEL_SEARCHES",
                str(DEFAULT_MAX_PARALLEL_SEARCHES),
            )
        ),
        top_k=int(os.getenv("VENTURESCOPE_SEARCH_TOP_K", str(DEFAULT_TOP_K))),
        llm_timeout_s=float(
            os.getenv("VENTURESCOPE_SEARCH_LLM_TIMEOUT_S", str(DEFAULT_LLM_TIMEOUT_S))
        ),
        cache_ttl_days=int(
            os.getenv("VENTURESCOPE_SEARCH_CACHE_TTL_DAYS", str(DEFAULT_CACHE_TTL_DAYS))
        ),
        enable_cache=_as_bool(os.getenv("VENTURESCOPE_SEARCH_ENABLE_CACHE"), default=True),
        max_transient_retries=int(
            os.getenv(
                "VENTURESCOPE_SEARCH_MAX_TRANSIENT_RETRIES",
                str(DEFAULT_MAX_TRANSIENT_RETRIES),
            )
        ),
        transient_retry_backoff_s=int(
            os.getenv(
                "VENTURESCOPE_SEARCH_TRANSIENT_RETRY_BACKOFF_S",
                str(DEFAULT_TRANSIENT_RETRY_BACKOFF_S),
            )
        ),
        lightpanda_bin=os.getenv("VENTURESCOPE_SEARCH_LIGHTPANDA_BIN", DEFAULT_LIGHTPANDA_BIN),
    )


__all__ = ["SearchSettings", "get_search_settings"]
