"""Public data types for the search subagent.

``SearchBudget`` is the runtime override the planner (or UI) passes
through ``search_field``. ``SearchTelemetry`` is always returned alongside
the evidence, even when the evidence is ``None`` (technical failure).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SearchBudget(BaseModel):
    """Per-call override of ``SearchSettings`` knobs.

    Any field left ``None`` falls back to the SearchSettings default.
    The planner builds this from ``st.session_state`` if the user has
    tweaked the UI Settings tab; otherwise it passes ``None`` and search
    uses env-configured defaults.
    """

    model_config = ConfigDict(frozen=True)

    max_tool_calls: int | None = None
    max_parallel_searches: int | None = None
    adk_model: str | None = None
    top_k: int | None = None


FinishReason = Literal[
    "finish",  # agent called finish — normal A or D path
    "budget_exhausted",  # B: hit max_tool_calls without finish
    "upstream_failure",  # C: ADK/LLM error after retries
]


class SearchTelemetry(BaseModel):
    """Always-returned diagnostics for one ``search_field`` call.

    Populated regardless of whether evidence is returned. Used for
    observability (loguru), UI hints ("searched 3 sources, 47s"),
    and tests.
    """

    n_agent_turns: int = 0
    """LLM decision rounds the agent ran."""

    n_tool_calls: int = 0
    """Total tool invocations (search + compute + finish)."""

    n_searches: int = 0
    """``search_sub_metric`` calls that hit the network (ADK + map-reduce)."""

    n_searches_cached: int = 0
    """``search_sub_metric`` calls served from Postgres cache."""

    n_compute: int = 0
    """``compute`` tool calls."""

    wall_s: float = 0.0
    """Wall-clock duration of the ``search_field`` call."""

    llm_calls: dict[str, int] = Field(default_factory=dict)
    """Per-tier LLM call counts, e.g. ``{"strong": 3, "weak": 5}``."""

    finish_reason: FinishReason | None = None
    """Why the agent loop ended."""

    error: str | None = None
    """Populated on B/C; ``None`` on A/D."""

    observations: list[dict[str, Any]] = Field(default_factory=list)
    """Turn-by-turn structured log (tool name, args, result, t0/t1) for debug."""

    sub_search_audits: list[dict[str, Any]] = Field(default_factory=list)
    """Per-sub-search audit trail for human/UI review. One entry per ``search_sub_metric``
    call, with ``query``, ``grounded_urls`` (raw from ADK), ``resolved_urls`` (after
    HEAD-resolve), ``fetched_urls`` (got content), ``dropped`` (URLs filtered out with
    relevance + note), ``n_kept``, ``cache_hit``. Not surfaced to the agent LLM —
    purely for observability."""


__all__ = ["FinishReason", "SearchBudget", "SearchTelemetry"]
