# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3.12 (venturescope)
#     language: python
#     name: venturescope
# ---

# %% [markdown]
# # Decompose Agent — Eval (n=20)
#
# Запускает агентный harness (3 инструмента: `search_sub_metric`, `compute`, `finish`)
# на всех 20 кейсах из `eval_cases.py`. Сравнивает с baseline из `search_pipeline_v2`.
#
# **Архитектура:** агент получает только `metric_definition` и сам решает:
# - что искать,
# - сколько sub-searches сделать,
# - какую формулу применить.
#
# Никаких hardcoded таксономий / формул в коде.
#
# **Связанная заметка:** Obsidian → `venturescope/decompose-agent-eval/plan.md`

# %% [markdown]
# ## Setup

# %%
from __future__ import annotations

import dataclasses
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd
import matplotlib.pyplot as plt  # noqa: E402

from simpleeval import EvalWithCompoundTypes, FeatureNotAvailable
from venturescope.llm.tools import ToolParam
from venturescope.planner.schema import BusinessIdea
from venturescope.planner.search import GoogleAdkSearch, _run_adk_async

_NB_DIR = Path.cwd() if "__file__" not in globals() else Path(__file__).parent
sys.path.insert(0, str(_NB_DIR))

from eval_cases import EVAL_CASES, PlannerSearchEvalCase  # noqa: E402
from search_pipeline_core import planner_settings, search_field, strong_llm  # noqa: E402

print(f"strong LLM (agent + reduce): {planner_settings.llm_model}")
print(f"eval cases: {len(EVAL_CASES)}")

# Один ADK на весь batch — кэширует HTTP-клиент, экономит время на инициализации
_ADK = GoogleAdkSearch(model=planner_settings.search_adk_model, crawl=False)

# Лог-файл для checkpoint после каждого кейса (на случай crash посередине batch)
_TS = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
LOG_PATH = _NB_DIR / "data" / f"agent_eval_{_TS}.log"
LOG_PATH.parent.mkdir(exist_ok=True)
print(f"log: {LOG_PATH}")

MAX_TOOL_CALLS = 9  # search × N + compute + finish; запас на 1-2 retry если compute упал
SEARCH_PARALLEL_WORKERS = 4  # сколько параллельных search_sub_metric в одном turn

# %% [markdown]
# ## Tool schemas — те же 3 инструмента, что в demo

# %%
TOOLS = [
    ToolParam(
        name="search_sub_metric",
        description=(
            "Search the web for one specific sub-metric value needed to compute the final metric. "
            "Returns: value (float or null), unit (str), confidence, source URL."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Web search query to find the value (be specific about location, year, role).",
                },
                "measurement_spec": {
                    "type": "string",
                    "description": (
                        "Exact extraction instruction for the map step: what value to extract, "
                        "in what unit, and what to exclude."
                    ),
                },
            },
            "required": ["query", "measurement_spec"],
        },
    ),
    ToolParam(
        name="compute",
        description=(
            "Evaluate an arithmetic formula with named variables. "
            "Use after all sub-metric searches are done. "
            "Returns the numeric result."
        ),
        parameters={
            "type": "object",
            "properties": {
                "formula": {
                    "type": "string",
                    "description": (
                        "Arithmetic expression using variable names you define. "
                        "Only +, -, *, /, () and numbers. No function calls."
                    ),
                },
                "variables": {
                    "type": "object",
                    "description": "Variable name → numeric value. Use names that match your formula.",
                    "additionalProperties": {"type": "number"},
                },
            },
            "required": ["formula", "variables"],
        },
    ),
    ToolParam(
        name="finish",
        description="Return the final result. Call this when you have computed the answer.",
        parameters={
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "Final numeric value in the target unit.",
                },
                "unit": {
                    "type": "string",
                    "description": "Unit of the result (e.g. 'GBP/month', '% per month').",
                },
                "confidence": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": "Confidence based on quality of sources found.",
                },
                "note": {
                    "type": "string",
                    "description": "One-line explanation of how you computed the result.",
                },
            },
            "required": ["value", "unit", "confidence", "note"],
        },
    ),
]

# %% [markdown]
# ## System prompt — параметризован по location и currency
#
# В demo `_LOCATION/_CURRENCY` были глобальными, что опасно для batch.
# Здесь — фабрика, которая возвращает свежий SYSTEM на каждый кейс.

# %%
def build_system(*, location: str, currency: str) -> str:
    max_searches = MAX_TOOL_CALLS - 2  # reserve 1 for compute, 1 for finish
    return f"""You are a market research analyst computing a single business metric.

You have three tools:
1. search_sub_metric — search the web for one atomic value (e.g. gross salary, tax rate, rent rate).
   If a search returns null, you may try one alternative query (counts against budget).
2. compute — apply an arithmetic formula to the values you found. Call once (or skip if the
   metric requires only one search and no arithmetic).
3. finish — return the final answer. Always call this last.

=== BUDGET ===

You have EXACTLY {MAX_TOOL_CALLS} tool calls total. Plan accordingly:
- Reserve 1 call for finish (mandatory — without it the result is lost).
- Reserve 1 call for compute (if you need arithmetic; skip if a single value answers the metric).
- That leaves AT MOST {max_searches} searches for COMPOSITE metrics,
  or 1 search + 0 compute + 1 finish = 2 calls for SIMPLE metrics.

Each tool result will include "_budget_remaining" — watch it shrink and finish before it hits 0.

=== PLAN FIRST, SEARCH SECOND ===

Before your first search, decompose the metric into the minimum set of atomic sub-metrics
needed. Combine related facts into one query if a single search can answer them — don't
split what doesn't need splitting. If a value is not found (null), use a reasonable default
and note it in finish — don't waste searches chasing marginal values.

=== PARALLEL SEARCHES ===

If multiple planned searches are INDEPENDENT (none depends on another's result), issue them
ALL in ONE turn — the harness executes them concurrently and saves wall time. Sequence
searches only when one truly depends on the value found by another.

=== ADDITIVE DECOMPOSITION — AVOID DOUBLE COUNTING ===

Before writing a formula like `A + B + C`, verify that A, B, C describe DISJOINT
real-world cost/quantity items — that no single dollar (or unit) could be counted
in more than one term. If two terms estimate the SAME underlying flow through
different lenses, summing them double-counts. Pick ONE term, do not sum.

Common trap — CAC (customer acquisition cost):
- Marketing-led CAC = paid marketing spend ÷ customers acquired through that funnel.
- Sales-led CAC = sales rep fully-loaded cost ÷ customers a rep closes.
These are ALTERNATIVE measurements of the same money flow, NOT additive components.
The right choices are:
  (a) marketing-only CAC (when acquisition is self-serve via paid channels), OR
  (b) sales-only CAC (when acquisition is outbound rep-driven), OR
  (c) blended CAC = (total marketing spend + total sales spend) ÷ total new customers.
Never (a) + (b). If the metric definition is ambiguous about scope, pick the
narrower interpretation and state your scope choice in the `finish` note.

Similar traps to watch for: LTV (gross margin LTV vs. revenue LTV — pick one),
fully-loaded salary (don't add benefits if "fully-loaded" already includes them),
unit economics components (don't both subtract and divide by the same cost).

=== RULES ===

- compute formula: only + - * / () and variable names. NEVER embed raw numbers in the
  formula string — put numbers in the `variables` dict and reference them by name.
  Use clear, snake_case variable names.
- No unrelated searches. Every search must serve the current metric.

=== UNITS — TWO RULES FOR TWO PLACES ===

(1) FINAL ANSWER in `finish`:
    Pass the value through with the unit as the source provided. Do NOT scale
    it. If a sub-metric came back as "5" with unit "%", finish with value=5,
    unit="%". The user's golden range uses the same convention as source data.

(2) ARITHMETIC inside `compute`:
    Percentages and fractions MUST be normalized to fractions BEFORE
    multiplication with absolute values.
    - If a sub-metric returned `X with unit "%"` and you multiply it with an
      absolute quantity (currency, count), write `... * X / 100 ...` in the
      formula, NOT just `... * X ...`. Mixing "5 %" with absolute units
      without `/ 100` is a 100x error.
    - Example:
        annual_revenue = 700000 CAD
        marketing_pct  = 8 (unit "%")
        CORRECT: monthly_budget = annual_revenue * marketing_pct / 100 / 12
        WRONG  : monthly_budget = annual_revenue * marketing_pct / 12
                                  (gives 100x too much)
    - If a sub-metric returned a fraction (`0.08` with unit `"fraction"`),
      use it directly without `/ 100`.
    - After `compute`, the result is now in absolute units → finish with the
      absolute unit (e.g., `CAD/month`), per rule (1).

=== CONTEXT ===

- Location: {location}
- Currency: {currency}
- Year: 2025–2026"""

# %% [markdown]
# ## Harness — изолированные executors на каждый кейс
#
# `make_executors` возвращает 3 функции + свой собственный список observations.
# Никакого разделяемого глобального состояния между кейсами.

# %%
def make_executors(
    *, location: str, currency: str, adk: GoogleAdkSearch, t_origin: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Возвращает (executors, observations). Каждое observation содержит
    `t0`, `t1`, `turn`, `lane` — для последующей визуализации последовательности
    и параллелизма tool calls. `t_origin` — момент старта кейса (perf_counter)."""
    observations: list[dict[str, Any]] = []

    def _execute_search(args: dict[str, Any], *, turn: int, lane: int) -> dict[str, Any]:
        query = args["query"]
        measurement_spec = args["measurement_spec"]

        t0 = time.perf_counter() - t_origin
        gr = _run_adk_async(adk._grounded_search(query, location=location))
        urls = [u.url for u in (gr.urls or [])]
        synth = gr.text or ""

        idea = BusinessIdea(
            description=query, location=location, currency=currency, today=date.today()
        )
        ev, _tel = search_field(
            idea=idea,
            target_field="decompose.sub_metric",
            field_doc=measurement_spec,
            measurement_spec=measurement_spec,
            grounding_urls_raw=urls,
            synthesis_text=synth,
            allow_per_area_rate=True,
        )
        t1 = time.perf_counter() - t_origin

        result = {
            "value": ev.value if ev else None,
            "unit": ev.unit if ev else None,
            "confidence": ev.confidence if ev else "low",
            "source": ev.primary_source_url if ev else None,
            "wall_s": round(t1 - t0, 2),
        }
        observations.append({
            "tool": "search_sub_metric",
            "turn": turn, "lane": lane, "t0": round(t0, 2), "t1": round(t1, 2),
            "query": query, **result,
        })
        return result

    def _execute_compute(args: dict[str, Any], *, turn: int, lane: int) -> dict[str, Any]:
        formula = args["formula"]
        variables = {k: float(v) for k, v in args.get("variables", {}).items()}

        if ";" in formula:
            raise ValueError("Multiple expressions not allowed")

        used_names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula))
        missing = used_names - set(variables.keys())
        if missing:
            example_name = sorted(missing)[0]
            raise ValueError(
                f"Formula uses variables not in `variables` dict: {sorted(missing)}. "
                f"Pass values for all of them. Example: "
                f'variables={{"{example_name}": <number>, ...}}. '
                f"Retry compute on your next turn with the correct variables."
            )

        t0 = time.perf_counter() - t_origin
        evaluator = EvalWithCompoundTypes(names=variables)
        evaluator.functions = {}
        try:
            result = float(evaluator.eval(formula))
        except FeatureNotAvailable as exc:
            raise ValueError(f"Unsafe formula: {exc}") from exc
        t1 = time.perf_counter() - t_origin

        observations.append({
            "tool": "compute",
            "turn": turn, "lane": lane, "t0": round(t0, 2), "t1": round(t1, 2),
            "formula": formula, "variables": variables, "result": result,
        })
        return {"result": result}

    def _execute_finish(args: dict[str, Any], *, turn: int, lane: int) -> dict[str, Any]:
        t_now = time.perf_counter() - t_origin
        observations.append({
            "tool": "finish",
            "turn": turn, "lane": lane, "t0": round(t_now, 2), "t1": round(t_now, 2),
            **args,
        })
        return args

    return (
        {
            "search_sub_metric": _execute_search,
            "compute": _execute_compute,
            "finish": _execute_finish,
        },
        observations,
    )

# %% [markdown]
# ## Результат одного кейса

# %%
@dataclass
class AgentCaseResult:
    case_id: str
    profile: str
    target_field: str
    metric_definition: str

    # Что вернул агент
    value: float | None
    unit: str | None
    confidence: str | None
    formula: str | None             # из последнего compute, или None если агент не вызвал compute
    variables: dict[str, float] | None = None   # named variables, переданные агентом в compute
    components: list[dict] = field(default_factory=list)  # все search_sub_metric observations
    note: str | None = None

    # Полный лог последовательности tool calls — turn, lane, t0, t1, tool, args, result.
    # Используется для визуализации (Gantt, граф) без перезапуска.
    events: list[dict] = field(default_factory=list)

    # Метрики работы
    n_searches: int = 0
    tool_calls: int = 0
    wall_s: float = 0.0
    n_turns: int = 0

    # Сравнение с golden
    golden_low: float | None = None
    golden_high: float | None = None
    golden_unit: str | None = None
    in_range: bool | None = None     # None если value is None

    # Ошибки
    error: str | None = None

# %% [markdown]
# ## Один кейс через агента

# %%
MAX_RETRIES = 2  # количество ретраев на транзиентные OpenAI 400 invalid_prompt; общий лимит попыток = MAX_RETRIES + 1
RETRY_BACKOFF_S = 8  # пауза перед ретраем — даёт модерации остыть


def _is_transient_openai_400(exc: BaseException) -> bool:
    """OpenAI moderation иногда false-positively флагует наш промпт как
    'invalid_prompt' с кодом 400. Это транзитное: ретрай через несколько секунд
    обычно проходит. Отличаем именно эту причину, не ретраим прочие 4xx."""
    msg = str(exc)
    return "invalid_prompt" in msg or ("Error code: 400" in msg and "policy" in msg.lower())


def run_case(case: PlannerSearchEvalCase, *, verbose: bool = False) -> AgentCaseResult:
    result = AgentCaseResult(
        case_id=case.id,
        profile=case.profile,
        target_field=case.target_field,
        metric_definition=case.metric_definition,
        value=None, unit=None, confidence=None, formula=None,
        golden_low=case.preferred_range_low,
        golden_high=case.preferred_range_high,
        golden_unit=case.unit,
    )

    last_exc: BaseException | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            t_origin = time.perf_counter()
            system_text = build_system(location=case.location, currency=case.idea_currency)
            executors, observations = make_executors(
                location=case.location, currency=case.idea_currency, adk=_ADK, t_origin=t_origin,
            )

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_text},
                {"role": "user", "content": f"Compute this metric:\n\n{case.metric_definition}"},
            ]

            tool_call_count = 0
            turn_idx = 0
            final_obs: dict[str, Any] | None = None

            while tool_call_count < MAX_TOOL_CALLS:
                turn = strong_llm.complete_with_tools(messages, TOOLS, temperature=0.0)
                messages.append(turn.assistant_message)

                if not turn.tool_calls:
                    if verbose:
                        print(f"  agent stopped without finish: {turn.text[:120]}")
                    break

                turn_idx += 1

                # Параллелим search_sub_metric вызовы внутри одного turn-а.
                # Каждому search'у в этом turn'е назначаем свою lane (0..k-1) — для визуализации.
                search_calls = [tc for tc in turn.tool_calls if tc.name == "search_sub_metric"]
                search_lane = {tc.id: i for i, tc in enumerate(search_calls)}
                results_by_id: dict[str, dict[str, Any]] = {}

                if len(search_calls) > 1:
                    def _run_one(tc: Any) -> tuple[str, dict[str, Any]]:
                        try:
                            return tc.id, executors[tc.name](
                                tc.parsed_arguments(),
                                turn=turn_idx,
                                lane=search_lane[tc.id],
                            )
                        except Exception as exc:
                            return tc.id, {"error": str(exc)}

                    with ThreadPoolExecutor(
                        max_workers=min(len(search_calls), SEARCH_PARALLEL_WORKERS)
                    ) as pool:
                        for tc_id, obs in pool.map(_run_one, search_calls):
                            results_by_id[tc_id] = obs

                # Идём по tool_calls в исходном порядке — для совместимости с tool_call_id pairing
                for tc in turn.tool_calls:
                    tool_call_count += 1
                    if verbose:
                        args_preview = json.dumps(tc.parsed_arguments())[:80]
                        print(f"  T{turn_idx} [{tool_call_count}/{MAX_TOOL_CALLS}] {tc.name}({args_preview})")

                    if tc.id in results_by_id:
                        obs = results_by_id[tc.id]
                    else:
                        # compute / finish / одиночный search в turn'е — последовательно, lane=0
                        args = tc.parsed_arguments()
                        try:
                            obs = executors[tc.name](args, turn=turn_idx, lane=0)
                        except Exception as exc:
                            obs = {"error": str(exc)}
                            if verbose:
                                print(f"    ERROR: {exc}")

                    # Бюджет-телеметрия в каждом результате — агент видит, сколько осталось
                    remaining = MAX_TOOL_CALLS - tool_call_count
                    obs_with_budget = {
                        **obs,
                        "_budget_remaining": f"{remaining}/{MAX_TOOL_CALLS} tool calls left",
                    }
                    if tc.name != "finish" and remaining <= 2:
                        obs_with_budget["_budget_warning"] = (
                            "Budget almost exhausted. You MUST call compute (if needed) and then "
                            "finish on your next turns, or the result will be lost."
                        )

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(obs_with_budget),
                    })

                    if tc.name == "finish":
                        final_obs = obs
                        break

                if final_obs is not None:
                    break

            wall = round(time.perf_counter() - t_origin, 1)

            # Распакуем observations в результат
            searches = [o for o in observations if o["tool"] == "search_sub_metric"]
            computes = [o for o in observations if o["tool"] == "compute"]

            result.components = [
                {"query": s["query"][:80], "value": s["value"], "unit": s["unit"],
                 "confidence": s["confidence"], "source": s["source"]}
                for s in searches
            ]
            # Полный лог — сериализуемый, без вложенных не-JSON объектов
            result.events = [dict(o) for o in observations]
            result.n_searches = len(searches)
            result.tool_calls = tool_call_count
            result.n_turns = turn_idx
            result.wall_s = wall
            if computes:
                result.formula = computes[-1]["formula"]
                result.variables = computes[-1]["variables"]

            if final_obs is not None and "value" in final_obs:
                result.value = float(final_obs["value"])
                result.unit = final_obs.get("unit")
                result.confidence = final_obs.get("confidence")
                result.note = final_obs.get("note")
                result.in_range = (
                    case.preferred_range_low <= result.value <= case.preferred_range_high
                )

            # Дошли сюда без эксепшена — выходим из retry-цикла
            return result

        except Exception as exc:
            last_exc = exc
            if attempt < MAX_RETRIES and _is_transient_openai_400(exc):
                if verbose:
                    print(f"  attempt {attempt+1}/{MAX_RETRIES+1} failed with transient 400; "
                          f"sleeping {RETRY_BACKOFF_S}s and retrying")
                time.sleep(RETRY_BACKOFF_S)
                continue
            # Либо не транзиентная ошибка, либо исчерпали ретраи — записываем и выходим
            result.error = f"{type(exc).__name__}: {exc}"
            return result

    # На случай если цикл закончился без return (не должно случаться)
    if last_exc is not None:
        result.error = f"{type(last_exc).__name__}: {last_exc}"
    return result

# %% [markdown]
# ## Smoke test — один кейс перед batch
#
# Берём mp-03 (London senior backend engineer) — он работает в demo.

# %%
_smoke_case = next(c for c in EVAL_CASES if c.id == "mp-03")
print(f"smoke: {_smoke_case.id}  {_smoke_case.metric_definition[:80]}...")
_smoke = run_case(_smoke_case, verbose=True)
print()
print(f"  value     : {_smoke.value}  {_smoke.unit}")
print(f"  formula   : {_smoke.formula}")
if _smoke.variables:
    vars_str = "  |  ".join(f"{k}={v:g}" for k, v in _smoke.variables.items())
    print(f"  variables : {vars_str}")
print(f"  n_searches: {_smoke.n_searches}")
print(f"  tool_calls: {_smoke.tool_calls}")
print(f"  in_range  : {_smoke.in_range}  (golden [{_smoke.golden_low}-{_smoke.golden_high}] {_smoke.golden_unit})")
print(f"  wall_s    : {_smoke.wall_s}")

# %% [markdown]
# ## Batch runner (все 20 кейсов)
#
# Последовательно (не параллельно — ADK + OpenAI rate limits).
# Checkpoint в лог после каждого кейса — если упадёт на кейсе 15, не потеряем первые 14.

# %%
def _append_log(result: AgentCaseResult) -> None:
    with LOG_PATH.open("a") as f:
        json.dump(dataclasses.asdict(result), f, ensure_ascii=False)
        f.write("\n")


results: list[AgentCaseResult] = []
batch_t0 = time.perf_counter()

for i, case in enumerate(EVAL_CASES, start=1):
    print(f"[{i:2d}/{len(EVAL_CASES)}] {case.id}  {case.profile:<22s}  {case.target_field_short}")
    r = run_case(case, verbose=False)
    results.append(r)
    _append_log(r)

    if r.error:
        marker, val_str = "ERR", r.error[:60]
    elif r.in_range is None:
        marker, val_str = " — ", "no value"
    else:
        marker = " ✓ " if r.in_range else " ✗ "
        val_str = (
            f"value={r.value:,.2f} {r.unit}  golden=[{r.golden_low:g}-{r.golden_high:g}]"
        )
    print(f"        {marker}  {val_str}  calls={r.tool_calls}  wall={r.wall_s}s")

batch_wall = round(time.perf_counter() - batch_t0, 1)
print(f"\nbatch wall_s: {batch_wall}  ({batch_wall / 60:.1f} min)")
print(f"jsonl log   : {LOG_PATH.name}  (per-case checkpoint)")

# Финальный JSON — массив всех результатов в одном файле (для удобства анализа)
JSON_PATH = LOG_PATH.with_suffix(".json")
with JSON_PATH.open("w") as f:
    json.dump(
        {
            "timestamp": _TS,
            "n_cases": len(results),
            "max_tool_calls": MAX_TOOL_CALLS,
            "model_strong": planner_settings.llm_model,
            "batch_wall_s": batch_wall,
            "results": [dataclasses.asdict(r) for r in results],
        },
        f,
        ensure_ascii=False,
        indent=2,
    )
print(f"json file   : {JSON_PATH.name}  (full batch dump)")

# %% [markdown]
# ## Results table

# %%
import pandas as pd  # noqa: E402

df = pd.DataFrame([
    {
        "id": r.case_id,
        "profile": r.profile,
        "field": r.target_field.split(".")[-1].split("[")[0],
        "value": r.value,
        "unit": r.unit or r.golden_unit,
        "low": r.golden_low,
        "high": r.golden_high,
        "hit": (
            "✓" if r.in_range is True
            else ("✗" if r.in_range is False else ("ERR" if r.error else "—"))
        ),
        "formula": (r.formula or "")[:50],
        "n_searches": r.n_searches,
        "tool_calls": r.tool_calls,
        "conf": r.confidence,
        "wall_s": r.wall_s,
    }
    for r in results
])
df

# %% [markdown]
# ## Сводные метрики

# %%
n_total = len(results)
n_hit = sum(1 for r in results if r.in_range is True)
n_miss = sum(1 for r in results if r.in_range is False)
n_no_value = sum(1 for r in results if r.in_range is None and not r.error)
n_err = sum(1 for r in results if r.error)

print(f"=== Agent eval ({_TS}) ===\n")
print(f"  Hit rate    : {n_hit}/{n_total}  ({n_hit / n_total * 100:.0f}%)")
print(f"  Miss        : {n_miss}/{n_total}")
print(f"  No value    : {n_no_value}/{n_total}")
print(f"  Errors      : {n_err}/{n_total}")
print()
print(f"  Avg tool calls : {sum(r.tool_calls for r in results) / n_total:.1f}")
print(f"  Avg searches   : {sum(r.n_searches for r in results) / n_total:.1f}")
print(f"  Total wall_s   : {sum(r.wall_s for r in results):.0f}s ({sum(r.wall_s for r in results) / 60:.1f} min)")

# По типу target field
print(f"\n  По target field:")
for field_short in sorted({r.target_field.split(".")[-1].split("[")[0] for r in results}):
    bucket = [r for r in results if r.target_field.split(".")[-1].split("[")[0] == field_short]
    hits = sum(1 for r in bucket if r.in_range is True)
    print(f"    {field_short:<32s}  {hits}/{len(bucket)}")

# По профилю
print(f"\n  По профилю:")
for profile in sorted({r.profile for r in results}):
    bucket = [r for r in results if r.profile == profile]
    hits = sum(1 for r in bucket if r.in_range is True)
    print(f"    {profile:<28s}  {hits}/{len(bucket)}")

# %% [markdown]
# ## Детальный breakdown misses и errors

# %%
for r in results:
    if r.in_range is True:
        continue
    print(f"─── {r.case_id}  [{r.profile}]  {r.target_field}")
    print(f"    metric: {r.metric_definition}")
    print(f"    golden: [{r.golden_low}-{r.golden_high}] {r.golden_unit}")
    if r.error:
        print(f"    ERROR : {r.error}")
    else:
        print(f"    got   : {r.value} {r.unit}  (conf={r.confidence})")
        print(f"    note  : {r.note}")
        if r.formula:
            print(f"    formula: {r.formula}")
        if r.variables:
            vars_str = "  |  ".join(f"{k}={v:g}" for k, v in r.variables.items())
            print(f"    vars  : {vars_str}")
        for c in r.components:
            val_str = f"{c['value']:,.4g} {c['unit']}" if c["value"] is not None else "null"
            print(f"      • {c['query'][:60]:<60s}  →  {val_str}  [{c['confidence']}]")
    print()

# %% [markdown]
# ## Ящики с усами — один ящик на кейс
#
# Для каждого из 20 кейсов: «ящик» = известный диапазон `[golden_low, golden_high]`,
# усы = ±10% и ±15% за его границы. Точка — значение агента, цвет = confidence
# (`high` / `medium` / `low`). Всё нормализовано к середине своего диапазона:
# `(x - mid) / mid * 100%`.

# %%
# Общие настройки и хелперы для графиков-«ящиков с усами».
# Используются и для основного эвала (cell ниже), и для subscription eval.

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Палитра confidence
CONF_COLORS = {
    "high":   "tab:green",
    "medium": "gold",
    "low":    "tab:red",
}


def _edge_pct(value: float | None, low: float, high: float) -> float | None:
    """% отклонения от ближайшей границы golden range.

    Внутри [low, high] → 0. Ниже low → отрицательное, выше high → положительное.
    Нормируется на ту границу, к которой ближе значение.
    """
    if value is None:
        return None
    if low <= value <= high:
        return 0.0
    if value < low:
        return (value - low) / low * 100 if low else None
    return (value - high) / high * 100 if high else None


# %%


_rows = []
for r in results:
    if r.golden_low is None or r.golden_high is None:
        continue
    mid = (r.golden_low + r.golden_high) / 2
    if mid == 0:
        continue
    low_pct = (r.golden_low - mid) / mid * 100
    high_pct = (r.golden_high - mid) / mid * 100
    value_pct = (r.value - mid) / mid * 100 if r.value is not None else None
    _rows.append({
        "case_id": r.case_id,
        "low": low_pct, "high": high_pct,
        "value": value_pct,
        "confidence": (r.confidence or "").lower(),
    })

# Сортируем по case_id — стабильный порядок (mp-01, mp-02, ...)
_rows.sort(key=lambda x: x["case_id"])

# CONF_COLORS / Line2D / matplotlib импорт берутся из ячейки общих настроек выше.

_bxp_stats = [
    {
        "med": 0.0,
        "q1": row["low"], "q3": row["high"],
        # Внешний ус = ±15 (теперь самый внешний уровень)
        "whislo": row["low"] - 15, "whishi": row["high"] + 15,
        "fliers": [],
        "label": row["case_id"],
    }
    for row in _rows
]

fig, ax = plt.subplots(figsize=(max(10, 0.6 * len(_rows)), 6))

ax.axhline(0, color="gray", lw=0.6, zorder=1)

ax.bxp(
    _bxp_stats,
    showfliers=False,
    widths=0.55,
    patch_artist=True,
    boxprops={"facecolor": "tab:blue", "alpha": 0.25, "edgecolor": "tab:blue"},
    medianprops={"color": "gray", "lw": 1, "linestyle": ":"},
    whiskerprops={"color": "tab:blue", "lw": 1},
    capprops={"color": "tab:blue", "lw": 1.5},  # внешний кап = ±15
)

# Промежуточный кап на ±10 — короткий тик поверх вертикального уса
for i, row in enumerate(_rows, start=1):
    half_w = 0.18
    ax.hlines(row["high"] + 10, i - half_w, i + half_w,
              colors="tab:cyan", lw=1.5, zorder=2)
    ax.hlines(row["low"] - 10, i - half_w, i + half_w,
              colors="tab:cyan", lw=1.5, zorder=2)

# Точки агента — цвет по confidence
for i, row in enumerate(_rows, start=1):
    v = row["value"]
    if v is None:
        ax.scatter(i, 0, marker="x", color="gray", s=40, zorder=4)
        continue
    color = CONF_COLORS.get(row["confidence"], "lightgray")
    v_plot = max(min(v, 200), -200)
    ax.scatter(i, v_plot, color=color, s=50, zorder=5, edgecolor="black", lw=0.6)
    if v_plot != v:
        ax.annotate(f"{v:+.0f}%", xy=(i, v_plot),
                    xytext=(i + 0.15, v_plot), fontsize=7, color=color)

ax.set_ylabel("Отклонение от середины golden, %")
ax.set_xticks(range(1, len(_rows) + 1))
ax.set_xticklabels([r["case_id"] for r in _rows], rotation=45, ha="right", fontsize=8)
ax.set_title("Агент vs golden: ящик = диапазон, усы = ±10 / ±15%; цвет точки = confidence")
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(-210, 210)

ax.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:green",
           markeredgecolor="black", markersize=8, label="confidence=high"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="gold",
           markeredgecolor="black", markersize=8, label="confidence=medium"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:red",
           markeredgecolor="black", markersize=8, label="confidence=low"),
    Line2D([0], [0], marker="x", color="gray", markersize=8, label="нет значения", lw=0),
], loc="upper right", fontsize=8)

plt.tight_layout()
plt.show()

# Сводка — кумулятивно по уровням толерантности
def _within(row, tier_pct: float | None) -> bool:
    v = row["value"]
    if v is None:
        return False
    if tier_pct is None:
        return row["low"] <= v <= row["high"]
    return row["low"] - tier_pct <= v <= row["high"] + tier_pct

n_total = len(_rows)
n_box = sum(_within(r, None) for r in _rows)
n_10  = sum(_within(r, 10) for r in _rows)
n_15  = sum(_within(r, 15) for r in _rows)
n_none = sum(1 for r in _rows if r["value"] is None)
print(f"в диапазоне : {n_box}/{n_total}  ({n_box / n_total * 100:.0f}%)")
print(f"в ±10%      : {n_10}/{n_total}  ({n_10 / n_total * 100:.0f}%)  [кумулятивно]")
print(f"в ±15%      : {n_15}/{n_total}  ({n_15 / n_total * 100:.0f}%)  [кумулятивно]")
print(f"мимо >±15%  : {n_total - n_15 - n_none}/{n_total}")
print(f"нет значения: {n_none}/{n_total}")

# Calibration: соответствует ли confidence реальной точности
print("\nCalibration по confidence (попало в ±10% / всего):")
for conf in ["high", "medium", "low"]:
    bucket = [r for r in _rows if r["confidence"] == conf and r["value"] is not None]
    if not bucket:
        continue
    hits = sum(1 for r in bucket if _within(r, 10))
    print(f"  {conf:<6s}  {hits}/{len(bucket)}  ({hits / len(bucket) * 100:.0f}%)")
no_conf = [r for r in _rows if r["confidence"] not in CONF_COLORS and r["value"] is not None]
if no_conf:
    print(f"  (без conf: {len(no_conf)})")

# %% [markdown]
# ## Gantt одного кейса — последовательность и параллелизм
#
# Перезапускаем один кейс с инструментацией, фиксируем для каждого tool call:
# turn index, lane (для параллельных вызовов в одном turn), `start_t`, `end_t`.
# Рисуем Gantt: ось X = время, Y = lane. Цвет бара = тип tool
# (`search_sub_metric` / `compute` / `finish`). Вертикальные пунктиры — границы turn'ов.
#
# По умолчанию трейсится `sr-05` (~3–4 мин wall). Чтобы другой кейс — поменяй
# `TRACE_CASE_ID`.

# %%
import json as _json
import time as _time
from concurrent.futures import ThreadPoolExecutor as _Pool

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TRACE_CASE_ID = "sr-05"


def trace_case(case_id: str):
    """Запускает один кейс и возвращает список событий tool calls с таймингом."""
    case = next(c for c in EVAL_CASES if c.id == case_id)
    events: list[dict] = []          # каждое: turn, lane, t0, t1, name, args, result
    t_origin = _time.perf_counter()

    # Базовые executors без буфера наблюдений — нам нужны только результаты, и мы пишем их в events
    base_execs, _ = make_executors(
        location=case.location, currency=case.idea_currency, adk=_ADK,
    )

    def _wrap_exec(name: str, lane: int, turn: int, args: dict) -> dict:
        t0 = _time.perf_counter() - t_origin
        try:
            res = base_execs[name](args)
        except Exception as exc:
            res = {"error": str(exc)}
        t1 = _time.perf_counter() - t_origin
        events.append({
            "turn": turn, "lane": lane, "name": name,
            "t0": t0, "t1": t1,
            "args": args, "result": res,
        })
        return res

    system_text = build_system(location=case.location, currency=case.idea_currency)
    messages: list[dict] = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": f"Compute this metric:\n\n{case.metric_definition}"},
    ]

    tool_call_count = 0
    turn_idx = 0
    final_obs: dict | None = None

    while tool_call_count < MAX_TOOL_CALLS:
        turn = strong_llm.complete_with_tools(messages, TOOLS, temperature=0.0)
        messages.append(turn.assistant_message)
        if not turn.tool_calls:
            break
        turn_idx += 1

        # Параллелим search'и одного turn'а — назначаем им lane'ы 0..k-1
        search_calls = [tc for tc in turn.tool_calls if tc.name == "search_sub_metric"]
        search_lane = {tc.id: i for i, tc in enumerate(search_calls)}
        results_by_id: dict = {}

        if len(search_calls) > 1:
            def _run_one(tc):
                lane = search_lane[tc.id]
                return tc.id, _wrap_exec(tc.name, lane, turn_idx, tc.parsed_arguments())

            with _Pool(max_workers=min(len(search_calls), SEARCH_PARALLEL_WORKERS)) as pool:
                for tc_id, obs in pool.map(_run_one, search_calls):
                    results_by_id[tc_id] = obs

        for tc in turn.tool_calls:
            tool_call_count += 1
            if tc.id in results_by_id:
                obs = results_by_id[tc.id]
            else:
                # compute / finish / одиночный search — последовательно, lane=0
                obs = _wrap_exec(tc.name, 0, turn_idx, tc.parsed_arguments())

            remaining = MAX_TOOL_CALLS - tool_call_count
            obs_with_budget = {
                **obs,
                "_budget_remaining": f"{remaining}/{MAX_TOOL_CALLS} tool calls left",
            }
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": _json.dumps(obs_with_budget),
            })
            if tc.name == "finish":
                final_obs = obs
                break

        if final_obs is not None:
            break

    return case, events


def plot_gantt(case, events: list[dict]) -> None:
    colors = {"search_sub_metric": "#4a90e2", "compute": "#27ae60", "finish": "#e67e22"}

    # Y = lane, X = время. Несколько turn'ов идут друг за другом по X (lane обнуляется).
    max_lane = max(e["lane"] for e in events) if events else 0
    fig, ax = plt.subplots(figsize=(13, max(3, 1 + max_lane * 0.7)))

    # Границы turn'ов — пунктирные линии
    turn_bounds = []
    cur_turn = None
    for e in sorted(events, key=lambda x: x["t0"]):
        if e["turn"] != cur_turn:
            turn_bounds.append(e["t0"])
            cur_turn = e["turn"]
    for x in turn_bounds[1:]:
        ax.axvline(x, color="gray", lw=0.6, linestyle=":", zorder=1)

    for e in events:
        dur = e["t1"] - e["t0"]
        bar = ax.barh(
            e["lane"], dur, left=e["t0"], height=0.7,
            color=colors.get(e["name"], "#888"),
            edgecolor="black", linewidth=0.6, zorder=2,
        )
        # Подпись поверх бара
        if e["name"] == "search_sub_metric":
            q = e["args"].get("query", "")
            label = q[:55] + ("…" if len(q) > 55 else "")
            val = e["result"].get("value")
            label_val = f"  → {val:.4g}" if isinstance(val, (int, float)) else "  → null"
        elif e["name"] == "compute":
            label = "compute"
            label_val = f"  = {e['result'].get('result', '?')}"
        else:
            label = "finish"
            label_val = f"  = {e['args'].get('value', '?')} {e['args'].get('unit', '')}"
        ax.text(e["t0"] + 0.5, e["lane"], f"{label}{label_val}",
                va="center", fontsize=8, color="white" if e["name"] != "finish" else "black",
                fontweight="bold", zorder=3)
        # turn-номер над баром
        ax.text(e["t0"] + dur / 2, e["lane"] + 0.42, f"T{e['turn']}",
                ha="center", fontsize=6.5, color="#555", zorder=3)

    ax.set_xlabel("wall, секунды")
    ax.set_ylabel("lane (параллельные вызовы в одном turn)")
    ax.set_yticks(range(max_lane + 1))
    ax.set_ylim(-0.6, max_lane + 0.6)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    total_wall = max(e["t1"] for e in events)
    ax.set_title(
        f"{case.id} · {case.target_field}  ·  "
        f"{len(events)} tool calls в {max(e['turn'] for e in events)} turns  ·  wall {total_wall:.0f}s"
    )
    ax.legend(handles=[Patch(color=c, label=n) for n, c in colors.items()],
              loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.show()


_case, _events = trace_case(TRACE_CASE_ID)
plot_gantt(_case, _events)


# %%

# %% [markdown]
# ## Простой граф вызовов (из сохранённых данных, без перезапуска)
#
# Печатает дерево вызовов одного кейса прямо из `results` — то, что уже посчитано.
# Параллелизм отмечается условно: предполагаем, что несколько `search` шли одним
# turn'ом (так оно и было в большинстве случаев — harness параллелит их через
# `ThreadPoolExecutor`). Точные границы turn'ов из сохранённого `components`
# восстановить нельзя.

# %%
def print_call_graph(case_id: str = "sr-05") -> None:
    r = next((x for x in results if x.case_id == case_id), None)
    if r is None:
        raise ValueError(f"case {case_id!r} not found")

    print(f"{r.case_id}  ({r.target_field.split('.')[-1].split('[')[0]})")
    print(f"profile={r.profile}  wall={r.wall_s:.0f}s  tool_calls={r.tool_calls}")
    print(f"metric: {r.metric_definition}")
    print(f"golden: [{r.golden_low:g}–{r.golden_high:g}] {r.golden_unit}")
    print("│")

    n = len(r.components)
    if n > 1:
        print(f"├── [parallel × {n}] search_sub_metric")
    elif n == 1:
        print("├── search_sub_metric")
    for i, c in enumerate(r.components):
        is_last = (i == n - 1)
        branch = "└──" if is_last else "├──"
        val = f"{c['value']:.4g} {c['unit']}" if c["value"] is not None else "null"
        q = c["query"][:60] + ("…" if len(c["query"]) > 60 else "")
        print(f"│   {branch} {q}")
        print(f"│       → {val}   [{c['confidence']}]")
    print("│")

    if r.formula:
        print("├── compute")
        print(f"│   formula: {r.formula}")
        if r.variables:
            for k, v in r.variables.items():
                print(f"│   {k} = {v:g}")
        print("│")

    print("└── finish")
    if r.value is not None:
        mid = (r.golden_low + r.golden_high) / 2
        dev = (r.value - mid) / mid * 100 if mid else 0
        hit = "HIT ✓" if r.in_range else "MISS ✗"
        print(f"    = {r.value:,.2f} {r.unit or ''}".rstrip())
        print(f"    conf={r.confidence}   {dev:+.0f}% от golden mid   {hit}")
    else:
        print(f"    error: {r.error}")


print_call_graph("sr-05")

# %%

# %% [markdown]
# # Subscription eval — 20 кейсов из `eval_cases_subscription.py`
#
# Прогон точно такого же агента, но на новой подборке 20 кейсов чисто под
# `subscription_recurring`. Golden ranges, источники и `segment_fit`
# заполнены внешним search-grounded агентом.

# %% [markdown]
# ## Загрузить предыдущий запуск (опционально)
#
# Поставить `LOAD_SUB_RUN = "<timestamp>"`, чтобы перезагрузить `sub_results` из `data/agent_eval_sub_<timestamp>.json` (или из `.log`-jsonl, если json не дописался) — позволяет пропустить batch runner ниже.
# `None` — использовать in-memory `sub_results` от batch-runner-а.
#
# Доступные timestamps в `data/`:
# - `20260517T164111Z`
# - `20260517T204901Z`
# - `20260517T221930Z`

# %%
# LOAD_SUB_RUN: str | None = None  # пример: "20260517T221930Z"
LOAD_SUB_RUN = "20260517T221930Z"

if LOAD_SUB_RUN:
    _sub_json = _NB_DIR / "data" / f"agent_eval_sub_{LOAD_SUB_RUN}.json"
    _sub_log = _NB_DIR / "data" / f"agent_eval_sub_{LOAD_SUB_RUN}.log"
    if _sub_json.exists():
        with _sub_json.open() as _f:
            _sub_dump = json.load(_f)
        sub_results = [AgentCaseResult(**r) for r in _sub_dump["results"]]
        _SUB_TS = _sub_dump["timestamp"]
        print(f"loaded {_sub_json.name}: {len(sub_results)} results, ts={_SUB_TS}")
    elif _sub_log.exists():
        sub_results = []
        with _sub_log.open() as _f:
            for _line in _f:
                _line = _line.strip()
                if not _line:
                    continue
                sub_results.append(AgentCaseResult(**json.loads(_line)))
        _SUB_TS = LOAD_SUB_RUN
        print(f"loaded {_sub_log.name} (jsonl): {len(sub_results)} results, ts={_SUB_TS}")
    else:
        raise FileNotFoundError(f"no .json/.log for ts={LOAD_SUB_RUN}")


# %% [markdown]
# ## Batch runner — subscription cases
#
# Последовательно, чекпоинт в отдельный лог-файл `agent_eval_sub_*.log`.

# %%
import importlib
import eval_cases_subscription  # noqa: F401
importlib.reload(eval_cases_subscription)

from eval_cases_subscription import SUBSCRIPTION_EVAL_CASES  # noqa: E402

_SUB_TS = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
SUB_LOG_PATH = _NB_DIR / "data" / f"agent_eval_sub_{_SUB_TS}.log"
SUB_LOG_PATH.parent.mkdir(exist_ok=True)
print(f"sub log: {SUB_LOG_PATH}")


def _append_sub_log(result: AgentCaseResult) -> None:
    with SUB_LOG_PATH.open("a") as f:
        json.dump(dataclasses.asdict(result), f, ensure_ascii=False)
        f.write("\n")


sub_results: list[AgentCaseResult] = []
sub_batch_t0 = time.perf_counter()

for i, case in enumerate(SUBSCRIPTION_EVAL_CASES, start=1):
    print(f"[{i:2d}/{len(SUBSCRIPTION_EVAL_CASES)}] {case.id}  "
          f"{case.location:<22s}  {case.target_field_short}")
    r = run_case(case, verbose=False)
    sub_results.append(r)
    _append_sub_log(r)

    if r.error:
        marker, val_str = "ERR", r.error[:60]
    elif r.in_range is None:
        marker, val_str = " — ", "no value"
    else:
        marker = " ✓ " if r.in_range else " ✗ "
        val_str = (
            f"value={r.value:,.4g} {r.unit}  golden=[{r.golden_low:g}-{r.golden_high:g}]"
        )
    print(f"        {marker}  {val_str}  calls={r.tool_calls}  wall={r.wall_s}s")

sub_batch_wall = round(time.perf_counter() - sub_batch_t0, 1)
print(f"\nbatch wall_s: {sub_batch_wall}  ({sub_batch_wall / 60:.1f} min)")
print(f"jsonl log   : {SUB_LOG_PATH.name}  (per-case checkpoint)")

SUB_JSON_PATH = SUB_LOG_PATH.with_suffix(".json")
with SUB_JSON_PATH.open("w") as f:
    json.dump(
        {
            "timestamp": _SUB_TS,
            "n_cases": len(sub_results),
            "max_tool_calls": MAX_TOOL_CALLS,
            "model_strong": planner_settings.llm_model,
            "batch_wall_s": sub_batch_wall,
            "results": [dataclasses.asdict(r) for r in sub_results],
        },
        f,
        ensure_ascii=False,
        indent=2,
    )
print(f"json file   : {SUB_JSON_PATH.name}  (full batch dump)")


# %% [markdown]
# ## Results table — subscription

# %%
sub_df = pd.DataFrame([
    {
        "id": r.case_id,
        "location": next(c.location for c in SUBSCRIPTION_EVAL_CASES if c.id == r.case_id),
        "field": r.target_field.split(".")[-1].split("[")[0],
        "value": r.value,
        "unit": r.unit or r.golden_unit,
        "low": r.golden_low,
        "high": r.golden_high,
        "hit": (
            "✓" if r.in_range is True
            else ("✗" if r.in_range is False else ("ERR" if r.error else "—"))
        ),
        "formula": (r.formula or "")[:50],
        "n_searches": r.n_searches,
        "tool_calls": r.tool_calls,
        "conf": r.confidence,
        "wall_s": r.wall_s,
    }
    for r in sub_results
])
sub_df

# %% [markdown]
# ## Сводные метрики — subscription

# %%
sub_n_total = len(sub_results)
sub_n_hit = sum(1 for r in sub_results if r.in_range is True)
sub_n_miss = sum(1 for r in sub_results if r.in_range is False)
sub_n_no_value = sum(1 for r in sub_results if r.in_range is None and not r.error)
sub_n_err = sum(1 for r in sub_results if r.error)

print(f"=== Subscription eval ({_SUB_TS}) ===\n")
print(f"  Hit rate    : {sub_n_hit}/{sub_n_total}  ({sub_n_hit / sub_n_total * 100:.0f}%)")
print(f"  Miss        : {sub_n_miss}/{sub_n_total}")
print(f"  No value    : {sub_n_no_value}/{sub_n_total}")
print(f"  Errors      : {sub_n_err}/{sub_n_total}")
print()
print(f"  Avg tool calls : {sum(r.tool_calls for r in sub_results) / sub_n_total:.1f}")
print(f"  Avg searches   : {sum(r.n_searches for r in sub_results) / sub_n_total:.1f}")
print(f"  Total wall_s   : {sum(r.wall_s for r in sub_results):.0f}s "
      f"({sum(r.wall_s for r in sub_results) / 60:.1f} min)")

# По target field
print(f"\n  По target field:")
for field_short in sorted({r.target_field.split(".")[-1].split("[")[0] for r in sub_results}):
    bucket = [r for r in sub_results
              if r.target_field.split(".")[-1].split("[")[0] == field_short]
    hits = sum(1 for r in bucket if r.in_range is True)
    print(f"    {field_short:<32s}  {hits}/{len(bucket)}")

# %% [markdown]
# ## Детальный breakdown misses и errors — subscription

# %%
for r in sub_results:
    if r.in_range is True:
        continue
    print(f"─── {r.case_id}  [{r.profile}]  {r.target_field}")
    print(f"    metric: {r.metric_definition}")
    print(f"    golden: [{r.golden_low}-{r.golden_high}] {r.golden_unit}")
    if r.error:
        print(f"    ERROR : {r.error}")
    else:
        print(f"    got   : {r.value} {r.unit}  (conf={r.confidence})")
        print(f"    note  : {r.note}")
        if r.formula:
            print(f"    formula: {r.formula}")
        if r.variables:
            vars_str = "  |  ".join(f"{k}={v:g}" for k, v in r.variables.items())
            print(f"    vars  : {vars_str}")
        for c in r.components:
            val_str = f"{c['value']:,.4g} {c['unit']}" if c["value"] is not None else "null"
            print(f"      • {c['query'][:60]:<60s}  →  {val_str}  [{c['confidence']}]")
    print()

# %% [markdown]
# ## Ящики с усами — subscription
#
# Тот же график, что и для основного эвала: ящик = golden range, усы ±10% и ±15%,
# точки окрашены по confidence агента.

# %%
# _edge_pct / CONF_COLORS / Line2D / matplotlib импорт — из ячейки общих настроек выше.

_sub_rows = []
for r in sub_results:
    if r.golden_low is None or r.golden_high is None:
        continue
    mid = (r.golden_low + r.golden_high) / 2
    if mid == 0:
        continue
    low_pct = (r.golden_low - mid) / mid * 100
    high_pct = (r.golden_high - mid) / mid * 100
    value_pct = (r.value - mid) / mid * 100 if r.value is not None else None
    edge_pct = _edge_pct(r.value, r.golden_low, r.golden_high)
    _sub_rows.append({
        "case_id": r.case_id,
        "low": low_pct, "high": high_pct,
        "value": value_pct,
        "edge": edge_pct,
        "confidence": (r.confidence or "").lower(),
    })

_sub_rows.sort(key=lambda x: x["case_id"])

_sub_bxp_stats = [
    {
        "med": 0.0,
        "q1": row["low"], "q3": row["high"],
        "whislo": row["low"] - 15, "whishi": row["high"] + 15,
        "fliers": [],
        "label": row["case_id"],
    }
    for row in _sub_rows
]

fig, ax = plt.subplots(figsize=(max(10, 0.6 * len(_sub_rows)), 6))
ax.axhline(0, color="gray", lw=0.6, zorder=1)

ax.bxp(
    _sub_bxp_stats,
    showfliers=False,
    widths=0.55,
    patch_artist=True,
    boxprops={"facecolor": "tab:blue", "alpha": 0.25, "edgecolor": "tab:blue"},
    medianprops={"color": "gray", "lw": 1, "linestyle": ":"},
    whiskerprops={"color": "tab:blue", "lw": 1},
    capprops={"color": "tab:blue", "lw": 1.5},
)

for i, row in enumerate(_sub_rows, start=1):
    half_w = 0.18
    ax.hlines(row["high"] + 10, i - half_w, i + half_w,
              colors="tab:cyan", lw=1.5, zorder=2)
    ax.hlines(row["low"] - 10, i - half_w, i + half_w,
              colors="tab:cyan", lw=1.5, zorder=2)

for i, row in enumerate(_sub_rows, start=1):
    v = row["value"]
    if v is None:
        ax.scatter(i, 0, marker="x", color="gray", s=40, zorder=4)
        continue
    color = CONF_COLORS.get(row["confidence"], "lightgray")
    v_plot = max(min(v, 200), -200)
    ax.scatter(i, v_plot, color=color, s=50, zorder=5, edgecolor="black", lw=0.6)
    if v_plot != v:
        ax.annotate(f"{v:+.0f}%", xy=(i, v_plot),
                    xytext=(i + 0.15, v_plot), fontsize=7, color=color)

ax.set_ylabel("Отклонение от середины golden, %")
ax.set_xticks(range(1, len(_sub_rows) + 1))
ax.set_xticklabels([r["case_id"] for r in _sub_rows], rotation=45, ha="right", fontsize=8)
ax.set_title("Subscription eval: ящик = диапазон, усы = ±10 / ±15%; цвет точки = confidence")
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(-210, 210)

ax.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:green",
           markeredgecolor="black", markersize=8, label="confidence=high"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="gold",
           markeredgecolor="black", markersize=8, label="confidence=medium"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:red",
           markeredgecolor="black", markersize=8, label="confidence=low"),
    Line2D([0], [0], marker="x", color="gray", markersize=8, label="нет значения", lw=0),
], loc="upper right", fontsize=8)

plt.tight_layout()
plt.show()


def _sub_within(row, tier_pct):
    v = row["value"]
    if v is None:
        return False
    if tier_pct is None:
        return row["low"] <= v <= row["high"]
    return row["low"] - tier_pct <= v <= row["high"] + tier_pct


sub_n_total_chart = len(_sub_rows)
sub_n_box = sum(_sub_within(r, None) for r in _sub_rows)
sub_n_10 = sum(_sub_within(r, 10) for r in _sub_rows)
sub_n_15 = sum(_sub_within(r, 15) for r in _sub_rows)
sub_n_none = sum(1 for r in _sub_rows if r["value"] is None)
print(f"в диапазоне : {sub_n_box}/{sub_n_total_chart}  ({sub_n_box / sub_n_total_chart * 100:.0f}%)")
print(f"в ±10%      : {sub_n_10}/{sub_n_total_chart}  ({sub_n_10 / sub_n_total_chart * 100:.0f}%)  [кумулятивно]")
print(f"в ±15%      : {sub_n_15}/{sub_n_total_chart}  ({sub_n_15 / sub_n_total_chart * 100:.0f}%)  [кумулятивно]")
print(f"мимо >±15%  : {sub_n_total_chart - sub_n_15 - sub_n_none}/{sub_n_total_chart}")
print(f"нет значения: {sub_n_none}/{sub_n_total_chart}")

print("\nCalibration по confidence (попало в ±10% / всего):")
for conf in ["high", "medium", "low"]:
    bucket = [r for r in _sub_rows if r["confidence"] == conf and r["value"] is not None]
    if not bucket:
        continue
    hits = sum(1 for r in bucket if _sub_within(r, 10))
    print(f"  {conf:<6s}  {hits}/{len(bucket)}  ({hits / len(bucket) * 100:.0f}%)")

# %% [markdown]
# ## Отклонение от ближайшей границы + ширина зоны попадания
#
# Тот же subscription eval, другая нормировка: y агента — знаковое **% отклонения от ближайшей границы** golden range (0 если значение внутри `[low, high]`, отрицательное — ниже `low`, положительное — выше `high`).
#
# Снизу — бар «ширина зоны попадания» = `(high − low) / mid × 100%`. Высокий бар — широкий допуск, низкий — узкое окно. Удобно соотносить: при широком окне промах = реально мимо; при узком — может быть «почти попал».

# %%
# _sub_rows / CONF_COLORS / _edge_pct / Line2D — из ячеек выше.

# Ширина зоны попадания в % относительно середины: (high - low) / mid * 100.
# Для каждого кейса даёт одно число — "насколько широкий golden range".
_sub_zone_widths = []
for row in _sub_rows:
    width = row["high"] - row["low"]  # уже в %-от-середины, low/high — отрицательное/положительное
    _sub_zone_widths.append(width)

fig, (ax_top, ax_bot) = plt.subplots(
    2, 1,
    figsize=(max(10, 0.6 * len(_sub_rows)), 6.5),
    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
    sharex=True,
)

# === Верх: edge_pct (точки) + линия y=0 = "внутри зоны" ===
ax_top.axhline(0, color="tab:green", lw=1.5, alpha=0.6, zorder=1,
               label="внутри golden range (edge = 0)")
ax_top.axhspan(-10, 10, color="tab:cyan", alpha=0.10, zorder=0)  # ±10% полоса
ax_top.axhline(10, color="tab:cyan", lw=0.8, ls="--", alpha=0.5)
ax_top.axhline(-10, color="tab:cyan", lw=0.8, ls="--", alpha=0.5)

for i, row in enumerate(_sub_rows, start=1):
    e = row["edge"]
    if e is None:
        ax_top.scatter(i, 0, marker="x", color="gray", s=40, zorder=4)
        continue
    color = CONF_COLORS.get(row["confidence"], "lightgray")
    e_plot = max(min(e, 150), -150)
    ax_top.scatter(i, e_plot, color=color, s=55, zorder=5, edgecolor="black", lw=0.6)
    if e_plot != e:
        ax_top.annotate(f"{e:+.0f}%", xy=(i, e_plot),
                        xytext=(i + 0.15, e_plot), fontsize=7, color=color)

ax_top.set_ylabel("% от ближайшей границы\n(0 = внутри зоны)")
ax_top.set_title("Subscription eval: отклонение от края + ширина зоны попадания")
ax_top.set_ylim(-160, 160)
ax_top.grid(axis="y", alpha=0.3)
ax_top.legend(handles=[
    Line2D([0], [0], color="tab:green", lw=1.5, alpha=0.6, label="внутри зоны (edge = 0)"),
    Line2D([0], [0], color="tab:cyan", lw=0.8, ls="--", alpha=0.7, label="±10% от границы"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:green",
           markeredgecolor="black", markersize=8, label="conf=high"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="gold",
           markeredgecolor="black", markersize=8, label="conf=medium"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:red",
           markeredgecolor="black", markersize=8, label="conf=low"),
    Line2D([0], [0], marker="x", color="gray", markersize=8, label="нет значения", lw=0),
], loc="upper right", fontsize=7, ncol=2)

# === Низ: ширина зоны попадания в % от середины ===
xs = range(1, len(_sub_rows) + 1)
ax_bot.bar(xs, _sub_zone_widths, color="tab:blue", alpha=0.4, edgecolor="tab:blue")
for x, w in zip(xs, _sub_zone_widths):
    ax_bot.annotate(f"{w:.0f}", xy=(x, w), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=7, color="tab:blue")
ax_bot.set_ylabel("Ширина зоны,\n% от середины")
ax_bot.set_xticks(list(xs))
ax_bot.set_xticklabels([r["case_id"] for r in _sub_rows], rotation=45, ha="right", fontsize=8)
ax_bot.grid(axis="y", alpha=0.3)
ax_bot.set_ylim(0, max(_sub_zone_widths) * 1.2 if _sub_zone_widths else 1)

plt.tight_layout()
plt.show()


# %% [markdown]
# ## Сравнение нескольких прогонов subscription
#
# Авто-подхват всех `data/agent_eval_sub_*.json`. Для каждого кейса:
#
# - голубой box — golden range `[low, high]` (нормированный к середине, как в графиках выше);
# - точка на каждый прогон, цвет = timestamp прогона;
# - заливка точки = агент попал в golden range, пустая = промах;
# - серая вертикаль = размах min..max между прогонами.
#
# Цель — увидеть, какие кейсы стабильны от прогона к прогону, а какие гуляют. Внизу — таблица spread% (макс − мин относительно середины) и hits.
#
# Чтобы взять конкретные прогоны вместо всех, задай `SUB_COMPARE_RUNS = ["20260517T164111Z", ...]`.

# %%
# Auto-load всех прогонов subscription из data/. Список можно перебить вручную.
SUB_COMPARE_RUNS: list[str] | None = None  # None = взять все; пример: ["20260517T164111Z", "20260517T221930Z"]

_sub_data_dir = _NB_DIR / "data"
if SUB_COMPARE_RUNS is None:
    _sub_run_paths = sorted(_sub_data_dir.glob("agent_eval_sub_*.json"))
else:
    _sub_run_paths = [_sub_data_dir / f"agent_eval_sub_{ts}.json" for ts in SUB_COMPARE_RUNS]

_sub_runs: dict[str, list[AgentCaseResult]] = {}
for _p in _sub_run_paths:
    with _p.open() as _f:
        _dump = json.load(_f)
    _sub_runs[_dump["timestamp"]] = [AgentCaseResult(**r) for r in _dump["results"]]

print(f"Loaded {len(_sub_runs)} run(s):")
for _ts, _rs in sorted(_sub_runs.items()):
    print(f"  {_ts}: {len(_rs)} cases")

# case_id -> {run_ts: AgentCaseResult}
_sub_by_case: dict[str, dict[str, "AgentCaseResult"]] = {}
for _ts, _rs in _sub_runs.items():
    for r in _rs:
        _sub_by_case.setdefault(r.case_id, {})[_ts] = r

# Готовим строки. Каноничный golden — из САМОГО СВЕЖЕГО прогона (т.к. eval_cases
# мог обновляться между прогонами — например, переезд fraction → %).
# Все точки нормируются к этому каноничному mid.
_compare_rows = []
_golden_warnings = []
for case_id in sorted(_sub_by_case):
    by_run = _sub_by_case[case_id]
    latest_ts = max(by_run)
    canon = by_run[latest_ts]
    if canon.golden_low is None or canon.golden_high is None:
        continue
    mid = (canon.golden_low + canon.golden_high) / 2
    if mid == 0:
        continue
    low_pct = (canon.golden_low - mid) / mid * 100
    high_pct = (canon.golden_high - mid) / mid * 100
    points = []  # (ts, value_pct, confidence, in_range)
    for ts, r in sorted(by_run.items()):
        if r.value is None:
            continue
        # Если golden у этого прогона ОТЛИЧАЕТСЯ от каноничного → eval сменил units/диапазон.
        # Точку всё равно нормируем к canon mid, но запоминаем warning.
        if (r.golden_low, r.golden_high) != (canon.golden_low, canon.golden_high):
            _golden_warnings.append((case_id, ts, (r.golden_low, r.golden_high),
                                     (canon.golden_low, canon.golden_high)))
        points.append((ts, (r.value - mid) / mid * 100, (r.confidence or "").lower(), r.in_range))
    _compare_rows.append({"case_id": case_id, "low": low_pct, "high": high_pct, "points": points})

if _golden_warnings:
    print("\n⚠ golden range менялся между прогонами (нормируем к самому свежему):")
    for cid, ts, old, new in _golden_warnings:
        print(f"   {cid}  run {ts}: {old} → canon {new}")

# Цвет на каждый прогон.
_run_ts_sorted = sorted(_sub_runs.keys())
_palette = plt.get_cmap("tab10").colors
_run_colors = {ts: _palette[i % len(_palette)] for i, ts in enumerate(_run_ts_sorted)}

fig, ax = plt.subplots(figsize=(max(10, 0.7 * len(_compare_rows)), 6))
ax.axhline(0, color="gray", lw=0.6, zorder=1)

_box_stats = [
    {"med": 0.0, "q1": r["low"], "q3": r["high"],
     "whislo": r["low"] - 15, "whishi": r["high"] + 15,
     "fliers": [], "label": r["case_id"]}
    for r in _compare_rows
]
ax.bxp(
    _box_stats, showfliers=False, widths=0.5, patch_artist=True,
    boxprops={"facecolor": "tab:blue", "alpha": 0.12, "edgecolor": "tab:blue"},
    medianprops={"color": "gray", "lw": 1, "linestyle": ":"},
    whiskerprops={"color": "tab:blue", "lw": 0.8},
    capprops={"color": "tab:blue", "lw": 1.0},
)

# Точки + размах
for i, row in enumerate(_compare_rows, start=1):
    vals = [p[1] for p in row["points"]]
    if len(vals) >= 2:
        ax.vlines(i, min(vals), max(vals), colors="gray", lw=0.6, alpha=0.5, zorder=2)
    n_runs = len(row["points"])
    for j, (ts, v_pct, _conf, _in_range) in enumerate(row["points"]):
        # Лёгкий jitter по X, чтобы перекрывающиеся точки разных прогонов не сливались.
        dx = (j - (n_runs - 1) / 2) * 0.10
        v_plot = max(min(v_pct, 200), -200)
        color = _run_colors[ts]
        ax.scatter(i + dx, v_plot, s=50, zorder=5,
                   edgecolor="black", facecolor=color, lw=0.5, marker="o")
        if v_plot != v_pct:
            ax.annotate(f"{v_pct:+.0f}%", xy=(i + dx, v_plot),
                        xytext=(i + dx + 0.12, v_plot), fontsize=6, color=color)

ax.set_ylabel("Отклонение от середины golden, %")
ax.set_xticks(range(1, len(_compare_rows) + 1))
ax.set_xticklabels([r["case_id"] for r in _compare_rows], rotation=45, ha="right", fontsize=8)
ax.set_title(f"Subscription eval: разброс между {len(_sub_runs)} прогонами")
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(-210, 210)

legend_handles = [
    Line2D([0], [0], marker="o", color=_run_colors[ts], markerfacecolor=_run_colors[ts],
           markersize=7, lw=0, label=ts)
    for ts in _run_ts_sorted
]
ax.legend(handles=legend_handles, loc="upper right", fontsize=7, ncol=2)
plt.tight_layout()
plt.show()

# Таблица стабильности
print(f"\nСтабильность по кейсам (spread = макс − мин среди прогонов, % от середины):")
print(f"{'case_id':<8s}  {'hits':>6s}  {'spread%':>8s}  values per run")
for row in _compare_rows:
    vals = [p[1] for p in row["points"]]
    if not vals:
        continue
    hits = sum(1 for p in row["points"] if p[3])
    spread = max(vals) - min(vals)
    vals_str = ", ".join(f"{v:+.0f}" for v in vals)
    print(f"{row['case_id']:<8s}  {hits}/{len(vals)}  {spread:>7.0f}%  {vals_str}")

# Сводный hit rate по прогонам
print("\nHit rate по прогонам:")
for ts in _run_ts_sorted:
    rs = _sub_runs[ts]
    hits = sum(1 for r in rs if r.in_range is True)
    total = sum(1 for r in rs if r.in_range is not None)
    if total:
        print(f"  {ts}: {hits}/{total}  ({hits / total * 100:.0f}%)")


# %%
