"""LLM tool-loop советника по рычагам.

Агент ведёт процесс и вызывает детерминированные инструменты калькулятора:
``goal_seek`` (поиск порога) и ``run_what_if`` (разовый прогон). LLM выбирает
рычаги и пишет нарратив; ЧИСЛА в итоговом отчёте берутся из записанных
результатов ``goal_seek``, а не из текста LLM — так перед комиссией не всплывут
выдуманные значения.
"""

from __future__ import annotations

import json
from typing import Any, get_args

from venturescope.calculators.goal_seek import (
    Direction,
    GoalSeekError,
    GoalSeekResult,
    LeverSpec,
    MetricName,
    list_levers,
)
from venturescope.calculators.goal_seek import evaluate as run_what_if
from venturescope.calculators.goal_seek import goal_seek as run_goal_seek
from venturescope.contracts import BusinessDocument
from venturescope.lever_advisor.config import LeverAdvisorSettings
from venturescope.lever_advisor.prompts import build_system, build_user
from venturescope.lever_advisor.schema import (
    GoalTarget,
    LeverAnalysis,
    LeverAnalysisStatus,
    LeverRecommendation,
)
from venturescope.llm.client import LLMClient
from venturescope.llm.tools import ToolParam
from venturescope.observability.logging import get_logger

log = get_logger(__name__)

_METRICS: list[str] = list(get_args(MetricName))
_DIRECTIONS: list[str] = list(get_args(Direction))


def _build_tools(lever_paths: list[str]) -> list[ToolParam]:
    return [
        ToolParam(
            name="goal_seek",
            description=(
                "Deterministically find the lever value at which a metric meets a target. "
                "Returns threshold, reached, plausibility (in_range/stretch/unreachable)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "lever_path": {
                        "type": "string",
                        "enum": lever_paths,
                        "description": "Which lever to turn.",
                    },
                    "metric": {
                        "type": "string",
                        "enum": _METRICS,
                        "description": "Target metric.",
                    },
                    "direction": {
                        "type": "string",
                        "enum": _DIRECTIONS,
                        "description": "at_least or at_most; omit to use the metric default.",
                    },
                    "target_value": {
                        "type": "number",
                        "description": "Threshold the metric must meet.",
                    },
                },
                "required": ["lever_path", "metric", "target_value"],
            },
        ),
        ToolParam(
            name="run_what_if",
            description="Run the calculator once with lever overrides; returns the metrics.",
            parameters={
                "type": "object",
                "properties": {
                    "overrides": {
                        "type": "object",
                        "additionalProperties": {"type": "number"},
                        "description": "Map lever_path → value.",
                    }
                },
                "required": ["overrides"],
            },
        ),
        ToolParam(
            name="finish",
            description="Return the final lever analysis. Call this last.",
            parameters={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["ok", "unsupported_goal", "no_reachable_lever"],
                        "description": "Outcome of the analysis.",
                    },
                    "metric": {
                        "type": ["string", "null"],
                        "enum": [*_METRICS, None],
                        "description": "Metric the goal maps to; null if unsupported.",
                    },
                    "direction": {
                        "type": ["string", "null"],
                        "enum": [*_DIRECTIONS, None],
                        "description": "Target direction; null if unsupported.",
                    },
                    "target_value": {
                        "type": ["number", "null"],
                        "description": "Target threshold; null if unsupported.",
                    },
                    "restated_goal": {
                        "type": "string",
                        "description": "Goal restated in one phrase in metric terms.",
                    },
                    "verdict": {
                        "type": "string",
                        "description": "One or two sentences summarising what it takes.",
                    },
                    "recommendations": {
                        "type": "array",
                        "description": "Top levers to recommend, strongest first.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "lever_path": {"type": "string", "enum": lever_paths},
                                "rationale": {
                                    "type": "string",
                                    "description": "One line: why this lever (no numbers).",
                                },
                            },
                            "required": ["lever_path", "rationale"],
                        },
                    },
                    "message": {
                        "type": ["string", "null"],
                        "description": "Explanation for unsupported_goal / no_reachable_lever.",
                    },
                },
                "required": ["status", "restated_goal", "verdict", "recommendations"],
            },
        ),
    ]


def _exec_goal_seek(
    document: BusinessDocument,
    args: dict[str, Any],
    lever_by_path: dict[str, LeverSpec],
    *,
    projection_months: int,
) -> tuple[dict[str, Any], GoalSeekResult | None]:
    lever_path = args.get("lever_path")
    metric = args.get("metric")
    if lever_path not in lever_by_path:
        return {"error": f"Unknown lever_path: {lever_path}"}, None
    if metric not in _METRICS:
        return {"error": f"Unsupported metric: {metric}"}, None
    try:
        result = run_goal_seek(
            document,
            lever_path,
            metric,  # type: ignore[arg-type]
            float(args["target_value"]),
            projection_months=projection_months,
            direction=args.get("direction"),
        )
    except (GoalSeekError, KeyError, ValueError, TypeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}, None
    obs = {
        "lever_path": result.lever_path,
        "current": result.current_lever_value,
        "threshold": result.threshold,
        "reached": result.reached,
        "plausibility": result.plausibility,
        "stretch_factor": result.stretch_factor,
        "base_metric_value": result.base_value,
    }
    return obs, result


def _exec_what_if(
    document: BusinessDocument, args: dict[str, Any], *, projection_months: int
) -> dict[str, Any]:
    raw = args.get("overrides") or {}
    try:
        overrides = {str(k): float(v) for k, v in raw.items()}
        metrics = run_what_if(document, overrides, projection_months=projection_months)
    except (GoalSeekError, ValueError, TypeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "break_even_month": metrics.break_even_month,
        "runway_months": metrics.runway_months,
        "ending_cash": metrics.ending_cash,
        "minimum_capital_required": metrics.minimum_capital_required,
        "ltv_to_cac_ratio": metrics.ltv_to_cac_ratio,
    }


def _recommendation(result: GoalSeekResult, rationale: str) -> LeverRecommendation:
    delta = (
        abs(result.threshold - result.current_lever_value) if result.threshold is not None else None
    )
    return LeverRecommendation(
        lever_path=result.lever_path,
        lever_label=result.lever_label,
        current_value=result.current_lever_value,
        target_value=result.threshold,
        delta_abs=delta,
        plausibility=result.plausibility,
        stretch_factor=result.stretch_factor,
        reached=result.reached,
        rationale=rationale,
    )


def _build_analysis_from_finish(
    args: dict[str, Any],
    *,
    document: BusinessDocument,
    goal_text: str,
    seek_results: dict[str, GoalSeekResult],
    settings: LeverAdvisorSettings,
    projection_months: int,
    lever_by_path: dict[str, LeverSpec],
) -> LeverAnalysis:
    status_raw = args.get("status", "ok")
    verdict = args.get("verdict") or ""
    message = args.get("message")

    if status_raw == "unsupported_goal":
        return LeverAnalysis(
            status=LeverAnalysisStatus.UNSUPPORTED_GOAL,
            goal_text=goal_text,
            target=None,
            verdict=verdict or "This goal cannot be mapped to a supported metric.",
            recommendations=[],
            message=message or args.get("restated_goal"),
        )

    metric = args.get("metric")
    direction = args.get("direction")
    target_value = args.get("target_value")
    target: GoalTarget | None = None
    if metric in _METRICS and target_value is not None:
        target = GoalTarget(
            metric=metric,  # type: ignore[arg-type]
            direction=direction if direction in _DIRECTIONS else "at_least",  # type: ignore[arg-type]
            target_value=float(target_value),
            restated=args.get("restated_goal") or goal_text,
        )

    recommendations: list[LeverRecommendation] = []
    for entry in args.get("recommendations") or []:
        if not isinstance(entry, dict):
            continue
        lever_path = entry.get("lever_path")
        rationale = entry.get("rationale") or ""
        if lever_path not in lever_by_path:
            continue
        result = seek_results.get(lever_path)
        # Если LLM сослался на не прогнанный рычаг — досчитываем сами по цели.
        if result is None and target is not None:
            try:
                result = run_goal_seek(
                    document,
                    lever_path,
                    target.metric,
                    target.target_value,
                    projection_months=projection_months,
                    direction=target.direction,
                )
            except (GoalSeekError, ValueError, TypeError):
                result = None
        if result is None:
            continue
        recommendations.append(_recommendation(result, rationale))
        if len(recommendations) >= settings.top_n_recommendations:
            break

    status = LeverAnalysisStatus.OK
    if status_raw == "no_reachable_lever" or not any(r.reached for r in recommendations):
        status = LeverAnalysisStatus.NO_REACHABLE_LEVER
    return LeverAnalysis(
        status=status,
        goal_text=goal_text,
        target=target,
        verdict=verdict or "See the levers below.",
        recommendations=recommendations,
        message=message,
    )


def run_lever_agent(
    *,
    document: BusinessDocument,
    goal_text: str,
    llm: LLMClient,
    settings: LeverAdvisorSettings,
    projection_months: int,
    lever_context: str,
    grounding_context: str,
) -> LeverAnalysis:
    """Прогоняет tool-loop и возвращает ``LeverAnalysis``."""
    levers = list_levers(document, projection_months=projection_months)
    lever_by_path = {lever.path: lever for lever in levers}
    tools = _build_tools(list(lever_by_path))

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": build_system(
                max_tool_calls=settings.max_tool_calls,
                max_levers=settings.max_levers_to_probe,
                top_n=settings.top_n_recommendations,
            ),
        },
        {
            "role": "user",
            "content": build_user(
                goal_text=goal_text,
                lever_context=lever_context,
                grounding_context=grounding_context,
            ),
        },
    ]

    seek_results: dict[str, GoalSeekResult] = {}
    n_calls = 0
    final: LeverAnalysis | None = None

    while n_calls < settings.max_tool_calls:
        try:
            turn = llm.complete_with_tools(messages, tools, temperature=0.0)
        except Exception as exc:  # noqa: BLE001
            log.warning("lever agent LLM failed: %s" % type(exc).__name__)  # noqa: UP031
            break
        messages.append(turn.assistant_message)
        if not turn.tool_calls:
            break

        for tc in turn.tool_calls:
            n_calls += 1
            args = tc.parsed_arguments()
            if tc.name == "goal_seek":
                obs, result = _exec_goal_seek(
                    document, args, lever_by_path, projection_months=projection_months
                )
                if result is not None:
                    seek_results[result.lever_path] = result
            elif tc.name == "run_what_if":
                obs = _exec_what_if(document, args, projection_months=projection_months)
            elif tc.name == "finish":
                final = _build_analysis_from_finish(
                    args,
                    document=document,
                    goal_text=goal_text,
                    seek_results=seek_results,
                    settings=settings,
                    projection_months=projection_months,
                    lever_by_path=lever_by_path,
                )
                obs = {"ok": True}
            else:
                obs = {"error": f"unknown tool: {tc.name}"}

            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(obs, default=str)}
            )
            if final is not None:
                break
        if final is not None:
            break

    if final is not None:
        return final

    # Бюджет исчерпан / LLM упала без finish — честный fallback.
    return LeverAnalysis(
        status=LeverAnalysisStatus.BLOCKED,
        goal_text=goal_text,
        target=None,
        verdict="The analysis could not be completed within the tool budget.",
        recommendations=[],
        message="No finish was produced by the agent.",
    )


__all__ = ["run_lever_agent"]
