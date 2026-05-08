"""Planner-local configuration.

Source of truth for planner behavior. Intentionally isolated from the app-wide
``venturescope.config.Settings``: the planner model name, timeout, iteration caps,
and checkpointer choice live here and only here. App ``Settings`` may supply only
cross-cutting runtime values (``fake_llm``, ``OPENAI_API_KEY``).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel


class PlannerSettings(BaseModel):
    """Planner-owned configuration.

    Defaults are deliberately fixed in code; if planner-specific overrides become
    necessary later they must be exposed here under planner-specific names
    (e.g. ``VENTURESCOPE_PLANNER_LLM_MODEL``), not via app ``Settings``.
    """

    llm_model: str = "gpt-5.4"
    llm_timeout_s: float = 30.0
    max_iters: int = 50
    max_attempts_per_field: int = 3
    max_calculation_attempts: int = 5
    checkpointer: Literal["memory", "postgres"] = "postgres"


@lru_cache(maxsize=1)
def get_planner_settings() -> PlannerSettings:
    return PlannerSettings()


__all__ = ["PlannerSettings", "get_planner_settings"]
