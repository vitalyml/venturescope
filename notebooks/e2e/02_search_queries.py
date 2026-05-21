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
#     display_name: Python (venturescope)
#     language: python
#     name: venturescope
# ---

# %% [markdown]
# # E2E: dry-run поисковых запросов
#
# Цель: увидеть полную картину поисковых запросов pipeline'а **без обращения
# в реальный веб**. LLM-вызовы для планирования и search-агентского loop'а
# остаются настоящими — именно они рождают запросы.
#
# **Два уровня запросов**:
#
# 1. **Planner** — `llm_plan` нода → `decision.search_query`. Это
#    высокоуровневая формулировка для одного поля. Один запрос на одно
#    решение план-ноды.
# 2. **Search-subagent** — внутри `run_search_agent` LLM-агент сам выбирает,
#    какие `search_sub_metric`-вызовы запустить. Один planner-query может
#    раскрыться в несколько sub-queries (если метрика декомпозируется).
#
# **Что замокано**:
# - `execute_sub_search` — возвращает фиктивный `FieldEvidence(value=None,
#   confidence='low')`. Реальный поход в Google ADK / Lightpanda / map-reduce
#   LLM'ы НЕ происходит.
# - LLM-вызовы планнера и search-агента работают как обычно — нам нужны
#   реальные модели, чтобы увидеть, какие запросы они формулируют.
#
# **Conversation**: `c4bde0b6-b42b-42d1-80df-03778493df18`, planner-checkpoint
# `1f155144-da24-6a6e-800d-dadac231aa31` (роутер завершён, `region=Serbia
# Beograd`, `currency=EUR`, `business_tier=indie` собраны; iter=4, planner
# ровно перед первым `plan_node` — decision ещё пустой).

# %% [markdown]
# ## 1. Setup — стартовое состояние

# %%
from __future__ import annotations

from typing import Any

from venturescope.config import get_settings
from venturescope.conversation.checkpointer import (
    build_checkpointer,
    build_checkpointer_pool,
)

CONVERSATION_ID = "c4bde0b6-b42b-42d1-80df-03778493df18"
START_CHECKPOINT_ID = "1f155144-da24-6a6e-800d-dadac231aa31"

settings = get_settings()
pool = build_checkpointer_pool(settings)
saver = build_checkpointer(pool)

start_tuple = saver.get_tuple(
    {
        "configurable": {
            "thread_id": f"{CONVERSATION_ID}:planner",
            "checkpoint_ns": "",
            "checkpoint_id": START_CHECKPOINT_ID,
        }
    }
)
start_pstate = start_tuple.checkpoint["channel_values"]
idea = start_pstate["idea"]

print("=== Idea ===")
print(f"  description:   {idea.description}")
print(f"  location:      {idea.location}")
print(f"  currency:      {idea.currency}")
print(f"  business_tier: {idea.business_tier}")
print()
print(f"=== Profile: {start_pstate['profile_name']} ===")
print("=== Critical parameters ===")
for p in start_pstate["critical_parameters"]:
    print(f"  - {p}")

# %% [markdown]
# ## 2. Мокаем `execute_sub_search` — без обращения в веб
#
# `_mock_execute_sub_search` записывает каждый `(query, measurement_spec)`
# в `RECORDED_SUB_QUERIES` и возвращает «no data». Патч ставим в **двух
# местах**: `search.subsearch` (основной namespace) и `search.agent`
# (там уже импортирован через `from … import execute_sub_search`).

# %%
from venturescope.planner.schema import FieldEvidence
from venturescope.search import agent as _agent_mod
from venturescope.search import subsearch as _subsearch_mod

RECORDED_SUB_QUERIES: list[dict[str, Any]] = []
_orig_execute_sub_search = _subsearch_mod.execute_sub_search


def _mock_execute_sub_search(query, measurement_spec, *, idea, **kwargs):
    RECORDED_SUB_QUERIES.append(
        {
            "query": query,
            "measurement_spec": measurement_spec,
        }
    )
    return (
        FieldEvidence(value=None, confidence="low", note="[mock] search not executed"),
        {
            "cache_key": "",
            "cache_hit": False,
            "error": None,
            "n_urls_grounded": 0,
            "n_urls_resolved": 0,
            "n_fetched": 0,
            "n_mapped": 0,
            "n_kept": 0,
            "synthesis_only": False,
            "grounded_urls": [],
            "resolved_urls": [],
            "fetched_urls": [],
            "dropped": [],
        },
    )


_subsearch_mod.execute_sub_search = _mock_execute_sub_search
_agent_mod.execute_sub_search = _mock_execute_sub_search
print("✓ execute_sub_search замокан в search.subsearch и search.agent")

# %% [markdown]
# ## 3. Прогоняем граф, ловим запросы на обоих уровнях
#
# Заводим in-memory checkpointer, сеем `start_pstate` как после
# `acquisition_gate`. Стрим граф и на каждом срабатывании `llm_plan` /
# `search`:
# - после `llm_plan` — смотрим `decision.search_query` (planner-level),
# - после `search` — забираем новые элементы из `RECORDED_SUB_QUERIES`
#   (sub-search-level), прикрепляем к текущему planner-решению.
#
# Граф остановится либо когда планнер уйдёт в `ask_user` (поле user-only
# или search-агент сдался), либо когда исчерпает iterations.

# %%
from langgraph.checkpoint.memory import MemorySaver

from venturescope.checkpoint_serde import build_serializer
from venturescope.planner.agent import _build_state_graph

dry_saver = MemorySaver(serde=build_serializer())
dry_graph = _build_state_graph().compile(checkpointer=dry_saver)
dry_cfg = {"configurable": {"thread_id": "dry-run-search-queries"}}
dry_graph.update_state(dry_cfg, start_pstate, as_node="acquisition_gate")

RECORDED_SUB_QUERIES.clear()
planner_decisions: list[dict[str, Any]] = []
current_planner_decision: dict[str, Any] | None = None
last_sub_count = 0
path: list[str] = []
last_decision_sig: tuple | None = None


def _decision_sig(dec: Any) -> tuple:
    return (dec.action, dec.target_field, dec.target_component, dec.search_query)


print("Бежим dry-run…\n")
for chunk in dry_graph.stream(None, dry_cfg, stream_mode="updates"):
    node = next(iter(chunk.keys()))
    path.append(node)

    # Capture decision after EVERY chunk by signature change — stream_mode="updates"
    # emits empty diffs for mutation-style nodes (plan_node returns whole state),
    # so binding to node-name == "llm_plan" misses subsequent iterations.
    st = dry_graph.get_state(dry_cfg)
    dec = st.values.get("decision")
    if dec is not None:
        sig = _decision_sig(dec)
        if sig != last_decision_sig:
            entry = {
                "iter": st.values.get("iterations"),
                "action": dec.action,
                "target_field": dec.target_field,
                "target_component": dec.target_component,
                "search_query": dec.search_query,
                "user_question": dec.user_question,
                "decision_origin": st.values.get("decision_origin"),
                "captured_after": node,
                "sub_queries": [],
            }
            planner_decisions.append(entry)
            last_decision_sig = sig
            if dec.action == "search":
                current_planner_decision = entry
                print(f"  [{entry['iter']}] search → {dec.target_field}")
                print(f"      query: {dec.search_query!r}")
                if dec.target_component:
                    print(f"      component: {dec.target_component!r}")
            else:
                current_planner_decision = None
                print(f"  [{entry['iter']}] {dec.action} → {dec.target_field}")
    else:
        # decision was cleared (likely by tick) — reset captured signature
        last_decision_sig = None

    if node == "search":
        new_subs = RECORDED_SUB_QUERIES[last_sub_count:]
        last_sub_count = len(RECORDED_SUB_QUERIES)
        if current_planner_decision is not None:
            current_planner_decision["sub_queries"].extend(new_subs)
            print(f"      → {len(new_subs)} sub-query(ies) от search-агента:")
            for s in new_subs:
                print(f"          · {s['query']!r}")

    if node == "__interrupt__":
        print("\n→ граф остановился на ask_user — планнер исчерпал search-попытки.")
        break

print(f"\nПуть: {' → '.join(path)}")
print(f"Всего planner-решений:    {len(planner_decisions)}")
print(f"Всего sub-queries:        {len(RECORDED_SUB_QUERIES)}")

# %% [markdown]
# ## 4. Сводная таблица: planner-query → sub-queries
#
# Видно, какие поля планнер пытался искать, какой формулировкой, и как
# search-агент эту формулировку дальше декомпозировал. Поля, которые
# планнер сразу отправил в `ask_user` (user-only fields), включены тоже —
# у них `action='ask_user'` и пустые `sub_queries`.

# %%
print("━" * 80)
for i, d in enumerate(planner_decisions, 1):
    tag = "search" if d["action"] == "search" else f"{d['action']}"
    print(f"\n[{i}] iter={d['iter']}  {tag}  ←  {d['target_field']}")
    if d["target_component"]:
        print(f"     component: {d['target_component']}")
    if d["search_query"]:
        print(f"     planner search_query:")
        print(f"       {d['search_query']!r}")
    if d["user_question"]:
        q = d["user_question"][:120] + ("…" if len(d["user_question"]) > 120 else "")
        print(f"     user_question:")
        print(f"       {q!r}")
    if d["sub_queries"]:
        print(f"     sub-queries ({len(d['sub_queries'])}):")
        for j, s in enumerate(d["sub_queries"], 1):
            print(f"       {j}. query: {s['query']!r}")
            if s.get("measurement_spec"):
                spec = s["measurement_spec"]
                spec = spec[:100] + ("…" if len(spec) > 100 else "")
                print(f"          spec:  {spec!r}")
print("\n" + "━" * 80)

# %% [markdown]
# ## 5. Анализ: какие поля геопривязаны, какие нет
#
# После фикса в `planner/prompts.py` (раздел про rate vs monetary fields)
# планнер должен:
# - для монетарных полей (`price_per_unit`, `acquisition_cost_per_customer`,
#   ` `core.opex_*`, salaries) — включать `Serbia` и `EUR`;
# - для rate-метрик (`monthly_churn_rate`, conversion и т.д.) — НЕ включать.
#
# Маркируем каждый planner-query по наличию location/currency, чтобы
# увидеть, насколько фикс держится в наших реальных запросах.

# %%
import re

LOCATION = (idea.location or "").lower()
CURRENCY = (idea.currency or "").upper()


def _has_location(q: str) -> bool:
    return bool(q) and LOCATION in q.lower()


def _has_currency(q: str) -> bool:
    return bool(q) and bool(re.search(rf"\b{re.escape(CURRENCY)}\b", q))


print(f"{'iter':>4}  {'field':40s}  {'loc':3s}  {'ccy':3s}  query")
print("-" * 80)
for d in planner_decisions:
    if d["action"] != "search":
        continue
    q = d["search_query"] or ""
    loc = "✓" if _has_location(q) else "—"
    ccy = "✓" if _has_currency(q) else "—"
    field_short = (d["target_field"] or "")[:40]
    qprint = (q[:60] + "…") if len(q) > 60 else q
    print(f"{d['iter']:>4}  {field_short:40s}   {loc}    {ccy}   {qprint}")
