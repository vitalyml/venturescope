"""Planner-local configuration.

Source of truth for planner behavior. Intentionally isolated from the app-wide
``venturescope.config.Settings``: the planner model name, timeout, iteration caps,
and checkpointer choice live here and only here. App ``Settings`` may supply only
cross-cutting runtime values (``fake_llm``, ``OPENAI_API_KEY``).

Search-related knobs (model, budget, parallelism, cache, lightpanda binary)
live in ``venturescope.search.config.SearchSettings`` — this module no
longer owns them now that ``search_node`` delegates to the search subagent.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_LLM_MODEL = "gpt-5.4"
DEFAULT_LLM_TIMEOUT_S = 30.0
DEFAULT_MAX_ITERS = 100
DEFAULT_MAX_ATTEMPTS_PER_FIELD = 3
DEFAULT_MAX_CALCULATION_ATTEMPTS = 5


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


@lru_cache(maxsize=1)
def get_planner_settings() -> PlannerSettings:
    # Load .env so planner env vars are available regardless of caller order.
    # Without this, callers that hit get_planner_settings() before any code path
    # that touches the app Settings (which itself loads dotenv) would see the
    # planner config cached at code defaults.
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
    )


__all__ = ["PlannerSettings", "get_planner_settings"]
