"""Planner-local configuration.

Source of truth for planner behavior. Intentionally isolated from the app-wide
``venturescope.config.Settings``: the planner model name, timeout, iteration caps,
and checkpointer choice live here and only here. App ``Settings`` may supply only
cross-cutting runtime values (``fake_llm``, ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, field_validator

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_LLM_MODEL = "gpt-5.4"
DEFAULT_LLM_TIMEOUT_S = 30.0
DEFAULT_MAX_ITERS = 50
DEFAULT_MAX_ATTEMPTS_PER_FIELD = 3
DEFAULT_MAX_CALCULATION_ATTEMPTS = 5
DEFAULT_LIGHTPANDA_BIN = "lightpanda"
DEFAULT_SEARCH_TOP_K = 5
DEFAULT_SEARCH_FETCH_TIMEOUT_S = 20.0
SearchBackend = Literal["lightpanda", "brave", "serper", "firecrawl", "gemini", "google_adk"]
DEFAULT_SEARCH_BACKEND: SearchBackend = "lightpanda"
_VALID_SEARCH_BACKENDS: tuple[SearchBackend, ...] = (
    "lightpanda",
    "brave",
    "serper",
    "firecrawl",
    "gemini",
    "google_adk",
)


class PlannerSettings(BaseModel):
    """Planner-owned configuration.

    Overrides come from planner-specific env vars (``VENTURESCOPE_PLANNER_*``),
    never from app ``Settings``. Code defaults apply when env vars are unset.
    """

    llm_model: str = DEFAULT_LLM_MODEL
    llm_timeout_s: float = DEFAULT_LLM_TIMEOUT_S
    max_iters: int = DEFAULT_MAX_ITERS
    max_attempts_per_field: int = DEFAULT_MAX_ATTEMPTS_PER_FIELD
    max_calculation_attempts: int = DEFAULT_MAX_CALCULATION_ATTEMPTS
    checkpointer: Literal["memory", "postgres"] = "postgres"
    lightpanda_bin: str = DEFAULT_LIGHTPANDA_BIN
    search_backend: SearchBackend = DEFAULT_SEARCH_BACKEND
    search_top_k: int = DEFAULT_SEARCH_TOP_K
    search_fetch_timeout_s: float = DEFAULT_SEARCH_FETCH_TIMEOUT_S
    search_adk_crawl: bool = False
    search_adk_model: str = "gemini-2.5-flash"

    @field_validator("search_adk_model")
    @classmethod
    def _validate_search_adk_model(cls, value: str) -> str:
        model = value.strip()
        if not model:
            raise ValueError("search_adk_model must be a non-empty string.")
        return model


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "on"}


def _validate_search_backend(value: str) -> SearchBackend:
    if value in _VALID_SEARCH_BACKENDS:
        return value  # type: ignore[return-value]
    valid = ", ".join(repr(b) for b in _VALID_SEARCH_BACKENDS)
    raise ValueError(
        f"Invalid VENTURESCOPE_PLANNER_SEARCH_BACKEND={value!r}; expected one of {valid}."
    )


@lru_cache(maxsize=1)
def get_planner_settings() -> PlannerSettings:
    # Load .env so planner env vars are available regardless of caller order.
    # Without this, callers that hit get_planner_settings() before any code path
    # that touches the app Settings (which itself loads dotenv) would see the
    # planner config cached at code defaults — past bug: scripts/run_planner.py
    # silently fell back to backend='lightpanda' even with firecrawl in .env.
    _ = load_dotenv(_PROJECT_ROOT / ".env")
    return PlannerSettings(
        llm_model=os.getenv("VENTURESCOPE_PLANNER_LLM_MODEL", DEFAULT_LLM_MODEL),
        llm_timeout_s=float(
            os.getenv("VENTURESCOPE_PLANNER_LLM_TIMEOUT_S", str(DEFAULT_LLM_TIMEOUT_S))
        ),
        max_iters=int(os.getenv("VENTURESCOPE_PLANNER_MAX_ITERS", str(DEFAULT_MAX_ITERS))),
        max_attempts_per_field=int(
            os.getenv(
                "VENTURESCOPE_PLANNER_MAX_ATTEMPTS_PER_FIELD",
                str(DEFAULT_MAX_ATTEMPTS_PER_FIELD),
            )
        ),
        max_calculation_attempts=int(
            os.getenv(
                "VENTURESCOPE_PLANNER_MAX_CALCULATION_ATTEMPTS",
                str(DEFAULT_MAX_CALCULATION_ATTEMPTS),
            )
        ),
        lightpanda_bin=os.getenv("VENTURESCOPE_PLANNER_LIGHTPANDA_BIN", DEFAULT_LIGHTPANDA_BIN),
        search_backend=_validate_search_backend(
            os.getenv("VENTURESCOPE_PLANNER_SEARCH_BACKEND", DEFAULT_SEARCH_BACKEND)
        ),
        search_top_k=int(os.getenv("VENTURESCOPE_PLANNER_SEARCH_TOP_K", str(DEFAULT_SEARCH_TOP_K))),
        search_fetch_timeout_s=float(
            os.getenv(
                "VENTURESCOPE_PLANNER_SEARCH_FETCH_TIMEOUT_S",
                str(DEFAULT_SEARCH_FETCH_TIMEOUT_S),
            )
        ),
        search_adk_crawl=_as_bool(os.getenv("VENTURESCOPE_PLANNER_SEARCH_ADK_CRAWL")),
        search_adk_model=os.getenv(
            "VENTURESCOPE_PLANNER_SEARCH_ADK_MODEL",
            "gemini-2.5-flash",
        ),
    )


__all__ = ["PlannerSettings", "get_planner_settings"]
