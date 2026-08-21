"""Конфигурация фичи «Анализ рычагов».

Overrides через ``VENTURESCOPE_LEVER_*`` env-переменные. Модель по умолчанию —
сильная (платная фича). ``projection_months`` сюда НЕ кладём: горизонт задаёт UI
(тот же, что у отображаемого расчёта) и передаёт в ``analyze_levers``.
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic import BaseModel, Field

DEFAULT_MODEL = "gpt-5.4"
DEFAULT_MAX_TOOL_CALLS = 12
DEFAULT_MAX_LEVERS_TO_PROBE = 5
DEFAULT_TOP_N_RECOMMENDATIONS = 3


class LeverAdvisorSettings(BaseModel):
    """Настройки агента-советника по рычагам."""

    model: str = Field(DEFAULT_MODEL, description="Сильная LLM для tool-loop и нарратива.")
    max_tool_calls: int = Field(
        DEFAULT_MAX_TOOL_CALLS, description="Потолок вызовов инструментов за один анализ."
    )
    max_levers_to_probe: int = Field(
        DEFAULT_MAX_LEVERS_TO_PROBE, description="Сколько рычагов агенту рекомендуется прогонять."
    )
    top_n_recommendations: int = Field(
        DEFAULT_TOP_N_RECOMMENDATIONS, description="Сколько карточек в итоговом отчёте."
    )


@lru_cache(maxsize=1)
def get_lever_advisor_settings() -> LeverAdvisorSettings:
    return LeverAdvisorSettings(
        model=os.getenv("VENTURESCOPE_LEVER_MODEL", DEFAULT_MODEL),
        max_tool_calls=int(
            os.getenv("VENTURESCOPE_LEVER_MAX_TOOL_CALLS", str(DEFAULT_MAX_TOOL_CALLS))
        ),
        max_levers_to_probe=int(
            os.getenv("VENTURESCOPE_LEVER_MAX_LEVERS", str(DEFAULT_MAX_LEVERS_TO_PROBE))
        ),
        top_n_recommendations=int(
            os.getenv("VENTURESCOPE_LEVER_TOP_N", str(DEFAULT_TOP_N_RECOMMENDATIONS))
        ),
    )


__all__ = ["LeverAdvisorSettings", "get_lever_advisor_settings"]
