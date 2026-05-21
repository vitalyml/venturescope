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
# # E2E прогон: реконструкция диалога и действий планнера
#
# Глубокий ресерч одного завершённого прогона. Берём conversation
# `c0f1db7e-b934-42f4-890d-4f9f297b70cd` (finalized, 38 сообщений,
# профиль `subscription_recurring`, идея — «Mobile app for habit tracking»).
#
# **Часть 1 — реконструкция хода действий пользователя и агента.**
#
# Источники данных:
# - `public.messages` — пары вопрос/ответ user ↔ assistant.
# - `messages.meta->'planner_events'` — лог шагов планнера для каждой
#   assistant-реплики (план → поиск → расчёт → finish).
# - `public.schema_snapshots` — снимки `BusinessDocument` после каждого
#   завершённого хода.

# %% [markdown]
# ## 1. Подключение к БД и загрузка сообщений

# %%
from __future__ import annotations

import json
import re
import textwrap
from collections import Counter
from typing import Any

import pandas as pd
import psycopg
from IPython.display import HTML, Markdown, display

from venturescope.config import get_settings

CONVERSATION_ID = "c0f1db7e-b934-42f4-890d-4f9f297b70cd"

settings = get_settings()
# psycopg ждёт «голый» postgres URL, без SQLAlchemy-префикса
raw_dsn = settings.database_url.replace("postgresql+psycopg://", "postgresql://")


def fetch_all(sql: str, *params: Any) -> list[dict[str, Any]]:
    with psycopg.connect(raw_dsn) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


conv_meta = fetch_all(
    "SELECT id, status, detected_profile, title, created_at, updated_at "
    "FROM conversations WHERE id = %s",
    CONVERSATION_ID,
)[0]
conv_meta

# %%
messages = fetch_all(
    "SELECT seq, role, content, created_at, turn_status, meta "
    "FROM messages WHERE conversation_id = %s ORDER BY seq",
    CONVERSATION_ID,
)
print(f"всего сообщений: {len(messages)}")
print(f"user:      {sum(1 for m in messages if m['role'] == 'user')}")
print(f"assistant: {sum(1 for m in messages if m['role'] == 'assistant')}")

# %% [markdown]
# ## 2. Хронологическая таблица диалога
#
# Сводная таблица — что пользователь сказал, что ответил агент, сколько
# planner-событий было в каждом ходе.

# %%
def _events_of(msg: dict[str, Any]) -> list[str]:
    if not msg.get("meta"):
        return []
    return list(msg["meta"].get("planner_events", []))


rows = []
for msg in messages:
    events = _events_of(msg)
    rows.append(
        {
            "seq": msg["seq"],
            "role": msg["role"],
            "when": msg["created_at"].strftime("%H:%M:%S"),
            "content": (msg["content"] or "").replace("\n", " ")[:90],
            "events": len(events),
        }
    )

dialog_df = pd.DataFrame(rows)
dialog_df

# %% [markdown]
# ## 3. Рендер диалога в виде чата
#
# Полные тексты реплик, в порядке `seq`. Под каждой assistant-репликой —
# свёрнутый список planner-событий этого хода (в Jupyter `<details>`
# раскрывается по клику).

# %%
def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_dialog(messages: list[dict[str, Any]]) -> HTML:
    blocks: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = _escape(msg["content"] or "")
        when = msg["created_at"].strftime("%H:%M:%S")
        events = _events_of(msg)

        if role == "user":
            bubble_bg = "#eef6ff"
            border = "#3b82f6"
            label = "🧑 user"
        else:
            bubble_bg = "#f6f6f6"
            border = "#9ca3af"
            label = "🤖 assistant"

        events_html = ""
        if events:
            lis = "".join(f"<li><code>{_escape(e)}</code></li>" for e in events)
            events_html = (
                f"<details style='margin-top:6px;'>"
                f"<summary>planner events ({len(events)})</summary>"
                f"<ul style='margin:6px 0 0 18px;padding:0;'>{lis}</ul>"
                f"</details>"
            )

        blocks.append(
            f"<div style='margin:8px 0;padding:8px 12px;border-left:3px solid {border};"
            f"background:{bubble_bg};border-radius:4px;'>"
            f"<div style='font-size:11px;color:#6b7280;'>"
            f"#{msg['seq']:02d} · {when} · {label}</div>"
            f"<div style='margin-top:4px;white-space:pre-wrap;'>{content}</div>"
            f"{events_html}"
            f"</div>"
        )
    return HTML("".join(blocks))


render_dialog(messages)

# %% [markdown]
# ## 4. Чем заполнялись поля: какое поле — за какой ход
#
# Из planner-событий легко вытащить какие поля приняты в каком ходе
# (`✓ <field> = <value> (conf=...)`) и какие были запрошены у пользователя
# (`→ asking you about <field>`).

# %%
ACCEPT_RE = re.compile(r"^✓\s+([a-z0-9_.]+)\s*=\s*(.+?)\s*\(conf=(high|medium|low)\)")
ASK_RE = re.compile(r"^→\s*asking you about\s+([a-z0-9_.]+)")
SEARCH_RE = re.compile(r"^🔍 search subagent → ([a-z0-9_.]+)")
SUBSEARCH_RE = re.compile(r"^🔍 sub-search · (.+?) · (.+?) · «")


field_history: list[dict[str, Any]] = []
for msg in messages:
    if msg["role"] != "assistant":
        continue
    for ev in _events_of(msg):
        if m := ACCEPT_RE.match(ev):
            field_history.append(
                {
                    "seq": msg["seq"],
                    "kind": "accepted",
                    "field": m.group(1),
                    "value": m.group(2),
                    "conf": m.group(3),
                }
            )
        elif m := ASK_RE.match(ev):
            field_history.append(
                {
                    "seq": msg["seq"],
                    "kind": "asked_user",
                    "field": m.group(1),
                    "value": None,
                    "conf": None,
                }
            )

field_df = pd.DataFrame(field_history)
field_df

# %% [markdown]
# ## 5. Поисковая активность: сколько вызовов, какие источники
#
# Лёгкое превью — детальный разбор поиска идёт во вторую часть ноутбука.

# %%
search_events: list[dict[str, Any]] = []
for msg in messages:
    if msg["role"] != "assistant":
        continue
    for ev in _events_of(msg):
        if m := SEARCH_RE.match(ev):
            search_events.append({"seq": msg["seq"], "kind": "subagent", "field": m.group(1)})
        elif m := SUBSEARCH_RE.match(ev):
            search_events.append(
                {
                    "seq": msg["seq"],
                    "kind": "sub_search",
                    "value": m.group(1).strip(),
                    "source": m.group(2).strip(),
                }
            )

search_df = pd.DataFrame(search_events)
print(f"всего search-событий: {len(search_df)}")
search_df.head(20)

# %%
sub_searches = search_df[search_df["kind"] == "sub_search"]
print("топ источников:")
display(Counter(sub_searches["source"]).most_common(15))
print(f"\n«no data»: {(sub_searches['value'] == 'no data').sum()} из {len(sub_searches)}")

# %% [markdown]
# ## 6. Снапшоты `BusinessDocument` по ходам
#
# Для каждого assistant-хода в `schema_snapshots` лежит снимок документа.
# Берём только заполненные поля верхнего уровня — чтобы увидеть, как
# документ растёт от хода к ходу.

# %%
snapshots = fetch_all(
    "SELECT s.created_at, s.message_id, s.business_schema, m.seq "
    "FROM schema_snapshots s JOIN messages m ON m.id = s.message_id "
    "WHERE s.conversation_id = %s ORDER BY m.seq",
    CONVERSATION_ID,
)
print(f"снапшотов: {len(snapshots)}")


def _filled_fields(doc: dict[str, Any], prefix: str = "") -> list[str]:
    """Список dot-путей, у которых есть Parameter.value или просто значение."""
    out: list[str] = []
    if not isinstance(doc, dict):
        return out
    if "value" in doc and not isinstance(doc["value"], (dict, list)):
        return [prefix.rstrip(".")] if doc["value"] is not None else []
    for k, v in doc.items():
        if k == "computed":
            continue
        path = f"{prefix}{k}"
        if isinstance(v, dict):
            out.extend(_filled_fields(v, prefix=f"{path}."))
        elif isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    out.extend(_filled_fields(item, prefix=f"{path}[{i}]."))
        elif v is not None:
            out.append(path)
    return out


growth_rows = []
prev_fields: set[str] = set()
for snap in snapshots:
    fields = set(_filled_fields(snap["business_schema"]))
    new = fields - prev_fields
    growth_rows.append(
        {
            "seq": snap["seq"],
            "total_fields": len(fields),
            "added_this_turn": len(new),
            "added": sorted(new),
        }
    )
    prev_fields = fields

growth_df = pd.DataFrame(growth_rows)
growth_df

# %% [markdown]
# ## 7. Итог части 1
#
# Что у нас теперь есть и что пойдёт во вторую часть:
#
# - Полный диалог отрендерен (ячейка 3), под каждой assistant-репликой —
#   planner events.
# - Видно, какие поля принимались / запрашивались на каждом ходе
#   (ячейка 4) и как рос `BusinessDocument` (ячейка 6).
# - Превью поисковой активности готово (ячейка 5).
#
# Часть 2 (отдельный ноутбук) — глубокий разбор поиска:
# чем агент искал, какие источники брал, где `no data`,
# где расчёт собирался по компонентам, и как это коррелирует с
# финальным `BusinessDocument`.

# %% [markdown]
# ## 8. Стартовое состояние для пошагового дебага
#
# Дальше отсюда пойдём по шагам через планнерский sub-graph и будем смотреть
# каждый search/sub-search на отдельном тике.
#
# В качестве «нулевого шага» берём **planner checkpoint
# `1f1545df-15fc-6b02-8010-d6890b25a009`** (namespace `c0f1db7e…:planner`):
#
# - роутер завершён → `profile_name = subscription_recurring`;
# - три базовых параметра собраны: `idea.location = Serbia`,
#   `idea.currency = EUR`, `idea.business_tier = indie`
#   (плюс `core.region` / `core.currency` как `Parameter`);
# - `attempts = [core.region, core.currency, core.business_tier]` — все три
#   закрыты;
# - `decision = None` — план-нода ещё не выбрала следующее действие.
#   Следующий же её вызов даёт `action=search` для
#   `revenue_streams[0].price_per_unit` (первое поле, которое ищется агентом).

# %%
from langgraph.checkpoint.postgres import PostgresSaver

from venturescope.conversation.checkpointer import build_checkpointer, build_checkpointer_pool

PLANNER_THREAD_ID = f"{CONVERSATION_ID}:planner"
START_PLANNER_CHECKPOINT_ID = "1f1545df-15fc-6b02-8010-d6890b25a009"

pool = build_checkpointer_pool(settings)
saver = build_checkpointer(pool)

start_cfg = {
    "configurable": {
        "thread_id": PLANNER_THREAD_ID,
        "checkpoint_ns": "",
        "checkpoint_id": START_PLANNER_CHECKPOINT_ID,
    }
}
start_tuple = saver.get_tuple(start_cfg)
assert start_tuple is not None, "стартовый checkpoint не найден"
start_pstate = start_tuple.checkpoint["channel_values"]
print("ключи planner state:", sorted(start_pstate.keys()))

# %%
# Базовые параметры на стартовом checkpoint'е
idea = start_pstate["idea"]
schema = start_pstate["schema"]
core = schema["core"]

print("=== BusinessIdea ===")
print(f"  description:    {idea.description}")
print(f"  location:       {idea.location}")
print(f"  currency:       {idea.currency}")
print(f"  business_tier:  {idea.business_tier}")
print(f"  language:       {idea.language}")
print(f"  today:          {idea.today}")

print("\n=== schema.core (Parameter) ===")
for k in ("region", "currency"):
    p = core.get(k) or {}
    print(f"  {k}: {p.get('value')!r} (status={p.get('status')}, source={p.get('source')!r})")

print("\n=== планнер ===")
print(f"  profile_name:        {start_pstate.get('profile_name')}")
print(f"  status:              {start_pstate.get('status')}")
print(f"  iterations:          {start_pstate.get('iterations')}")
print(f"  attempts ({len(start_pstate.get('attempts') or [])}):")
for a in start_pstate.get("attempts") or []:
    print(f"    - {a}")
print(f"  decision:            {start_pstate.get('decision')}")
print(f"  last_user_answer:    {start_pstate.get('last_user_answer')!r}")
print(f"  critical_parameters ({len(start_pstate.get('critical_parameters') or [])}):")
for p in (start_pstate.get("critical_parameters") or [])[:10]:
    print(f"    - {p}")

# %% [markdown]
# ## 9. Шаг 1: первая `llm_plan`-нода
#
# Стартовое состояние (`start_pstate`, секция 8) кладём в **in-memory checkpointer**
# и крутим план-граф ровно на одну ноду. По `branch:to:llm_plan` следующей
# выполнится `llm_plan` — там агент решает, что делать дальше (ожидаемо:
# `action=search`, `target=revenue_streams[0].price_per_unit`).
#
# Используем `as_node="acquisition_gate"` — LangGraph будет считать, что
# acquisition-гейт только что отработал и роутер уже направил на `llm_plan`.

# %%
from langgraph.checkpoint.memory import MemorySaver

from venturescope.checkpoint_serde import build_serializer
from venturescope.planner.agent import _build_state_graph

# Ячейка самодостаточная: если ячейки 8 ещё не прогоняли — подтянем checkpoint сами.
if "start_pstate" not in dir():
    from venturescope.config import get_settings
    from venturescope.conversation.checkpointer import (
        build_checkpointer,
        build_checkpointer_pool,
    )

    CONVERSATION_ID = "c0f1db7e-b934-42f4-890d-4f9f297b70cd"
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    saver = build_checkpointer(pool)
    start_tuple = saver.get_tuple(
        {
            "configurable": {
                "thread_id": f"{CONVERSATION_ID}:planner",
                "checkpoint_ns": "",
                "checkpoint_id": "1f1545df-15fc-6b02-8010-d6890b25a009",
            }
        }
    )
    start_pstate = start_tuple.checkpoint["channel_values"]

DEBUG_THREAD_ID = "debug:c0f1db7e:step-from-1f1545df15fc"

debug_saver = MemorySaver(serde=build_serializer())
debug_graph = _build_state_graph().compile(checkpointer=debug_saver)
debug_cfg = {"configurable": {"thread_id": DEBUG_THREAD_ID}}

# Засеваем in-memory checkpointer стартовым состоянием «как будто только что
# отработала acquisition_gate» — следующий шаг будет llm_plan.
debug_graph.update_state(debug_cfg, start_pstate, as_node="acquisition_gate")

# Прокручиваем ровно одну ноду.
step_iter = debug_graph.stream(None, debug_cfg, stream_mode="updates")
step1 = next(step_iter)

node_name, node_update = next(iter(step1.items()))
print(f"=== выполнилась нода: {node_name} ===\n")
for k, v in node_update.items():
    print(f"--- {k} ---")
    print(repr(v)[:1200])
    print()

# %% [markdown]
# ## 10. Шаг 2: `decision_policy` — политики поверх решения LLM
#
# После `llm_plan` в state записан `decision`. Между `llm_plan` и любым
# исполнителем (`search` / `calculate` / `ask_user`) есть **обязательный
# гейт `decision_policy`** — direct edge `llm_plan → decision_policy`,
# без conditional.
#
# Что эта нода делает (см. `decision_policy_node` в planner/agent.py):
#
# - `_normalize_decision` — валидирует, что поля decision внутренне согласованы;
# - `_apply_calculator_policy` — если `action=calculate` и лимит попыток
#   достигнут, конвертит в `ask_user`;
# - `_redirect_premature_ask_for_web_field` — если `action=ask_user` для поля,
#   которое можно искать в вебе, **переписывает на `search`**;
# - `_redirect_derived_direct_decision` — если `action=ask_user` для
#   производного поля (total = сумма компонент), заменяет на `calculate`;
# - запоминает `decision_origin` (`llm` / `acquisition` / `policy:<reason>`)
#   — это «кто на самом деле принял это решение».
#
# Если все политики устроены — пропускает `decision` дальше как есть.
#
# **Что увидим ниже:** «до → апдейт ноды → после». Если `action` или
# `target_field` поменялись, либо если изменилось `decision_origin` — это
# политика вмешалась. Если всё совпадает — LLM-решение прошло как есть.

# %%
from venturescope.planner.schema import PlannerDecision


def _fmt_decision(d: PlannerDecision | None, indent: str = "    ") -> str:
    if d is None:
        return f"{indent}(None)"
    lines = [f"{indent}action        = {d.action!r}"]
    if d.target_field is not None:
        lines.append(f"{indent}target_field  = {d.target_field!r}")
    if d.target_component is not None:
        lines.append(f"{indent}target_comp.  = {d.target_component!r}")
    if d.search_query:
        lines.append(f"{indent}search_query  = {d.search_query!r}")
    if d.user_question:
        q = d.user_question[:80] + ("…" if len(d.user_question) > 80 else "")
        lines.append(f"{indent}user_question = {q!r}")
    return "\n".join(lines)


# --- 1. СОСТОЯНИЕ ДО ШАГА ---
state_before = debug_graph.get_state(debug_cfg)
print("━" * 72)
print("⟵ ВХОД  (что decision_policy получит)")
print("━" * 72)
print(f"  next-to-run :  {state_before.next}")
print(f"  decision    :  ← из llm_plan")
print(_fmt_decision(state_before.values.get("decision"), indent="                 "))
print(f"  decision_origin: {state_before.values.get('decision_origin')!r}")

# --- 2. ВЫПОЛНЕНИЕ ОДНОЙ НОДЫ ---
chunk = next(debug_graph.stream(None, debug_cfg, stream_mode="updates"))
node_name, node_update = next(iter(chunk.items()))
print()
print("━" * 72)
print(f"⚙ ВЫПОЛНИЛАСЬ НОДА: {node_name!r}")
print("━" * 72)
print(f"  она вернула апдейты в state:")
for k, v in node_update.items():
    s = repr(v)
    s = s if len(s) <= 220 else s[:220] + "…"
    print(f"    • {k}: {s}")

# --- 3. СОСТОЯНИЕ ПОСЛЕ ---
state_after = debug_graph.get_state(debug_cfg)
print()
print("━" * 72)
print("⟶ ВЫХОД  (с какого checkpoint'а пойдёт дальше)")
print("━" * 72)
print(f"  next-to-run :  {state_after.next}")
print(f"  decision    :  ← после политик")
print(_fmt_decision(state_after.values.get("decision"), indent="                 "))
print(f"  decision_origin: {state_after.values.get('decision_origin')!r}")

# --- 4. КОРОТКАЯ ИНТЕРПРЕТАЦИЯ ---
db = state_before.values.get("decision")
da = state_after.values.get("decision")
print()
if db is None and da is not None:
    print("→ политика СОЗДАЛА decision (например, из static-acquisition task).")
elif db is not None and da is not None and (
    db.action != da.action or db.target_field != da.target_field
):
    print("→ политика ИЗМЕНИЛА решение (например, ask_user→search для web-поля).")
else:
    print(f"→ политика оставила решение без изменений.")
print(f"   следующей бежит:  {state_after.next}")

# %% [markdown]
# ## 11. Шаг 3: `search` — search-subagent в работе
#
# Это «жирная» нода. Граф вызывает `search_field(...)` из `venturescope.search`,
# а тот запускает **отдельного LLM-агента с web-tool**, который сам:
#
# 1. (опционально) декомпозирует поле на компоненты (если в
#    `dynamic_decompositions` есть рецепт — для `variable_cost_per_unit` мы
#    видели его в шаге 1);
# 2. формулирует sub-search-запросы и крутит их через Lightpanda
#    (= безголовый Chromium, реальные HTTP-запросы);
# 3. для каждой страницы достаёт numeric evidence + source URL;
# 4. может «синтезировать» итог через `compute` tool (например, среднее
#    двух источников или сумма компонент).
#
# Возвращает в state апдейты:
#
# - `attempts[target]` ← новый `Attempt` с outcome=`filled` / `no_data`;
# - `schema[target]` ← патч поля (`value`, `unit`, `currency`, `source`,
#   `source_refs`, `confidence`, `status`);
# - `last_observation = None` — это сигнал для `route_after_search`
#   пойти назад в `tick` (не в `observe`), потому что evidence уже
#   распарсена внутри search-агента.
#
# **Что мы ожидаем для `price_per_unit`**: в оригинальном прогоне (планнер
# events на seq=11) это поле получило `3.095 EUR/month (conf=high)` с
# источником `checkthat.ai`. Сейчас наш re-run пойдёт по тем же шагам, но
# поскольку запрос идёт в реальный веб через настоящий LLM — точные
# числа и источники могут немного отличаться.
#
# ⚠ Шаг занимает 30–120 секунд (LLM + web fetches). Если в `.env` нет
# `OPENAI_API_KEY` или Lightpanda не настроен — упадёт.

# %%
import time

# --- 1. ВХОД: что search получит ---
state_before_search = debug_graph.get_state(debug_cfg)
dec = state_before_search.values["decision"]
idea_in = state_before_search.values["idea"]

print("━" * 72)
print("⟵ ВХОД в search-ноду")
print("━" * 72)
print(f"  target_field        : {dec.target_field!r}")
print(f"  target_component    : {dec.target_component!r}")
print(f"  search_query        : {dec.search_query!r}")
print(f"  idea.location       : {idea_in.location!r}")
print(f"  idea.currency       : {idea_in.currency!r}")
print(f"  idea.business_tier  : {idea_in.business_tier!r}")
print(f"  attempts на это поле уже было: "
      f"{len(state_before_search.values['attempts'].get(dec.target_field, []))}")

# --- 2. ШАГ (с замером времени) ---
print()
print("⚙ запускаю search_field(...). это реальный LLM + веб; жди до ~120 сек…")
t0 = time.time()
chunk = next(debug_graph.stream(None, debug_cfg, stream_mode="updates"))
elapsed = time.time() - t0
node_name, node_update = next(iter(chunk.items()))
print(f"⚙ нода '{node_name}' отработала за {elapsed:.1f} сек\n")

# --- 3. ВЫХОД: что нода положила в state ---
state_after_search = debug_graph.get_state(debug_cfg)
sa = state_after_search.values

# 3a. attempts: что записалось в журнал попыток для price_per_unit
new_attempts = sa["attempts"].get(dec.target_field, [])
print("━" * 72)
print(f"⟶ ATTEMPTS[{dec.target_field}]")
print("━" * 72)
for att in new_attempts:
    print(f"  iter={att.iteration}  action={att.action!r}  outcome={att.outcome!r}")
    print(f"    query: {att.query_or_question!r}")
    print(f"    note:  {att.note!r}")
    if att.source_urls:
        for url in att.source_urls:
            print(f"    src:   {url}")

# 3b. schema patch на target_field
def _resolve_path(schema, path):
    """Тривиальный резолвер вида 'revenue_streams[0].price_per_unit'."""
    import re as _re

    cur = schema
    for token in _re.findall(r"([a-zA-Z_]\w*)(?:\[(\d+)\])?", path):
        name, idx = token
        if not name:
            continue
        cur = cur[name]
        if idx:
            cur = cur[int(idx)]
    return cur

before_param = _resolve_path(state_before_search.values["schema"], dec.target_field)
after_param = _resolve_path(sa["schema"], dec.target_field)

print()
print("━" * 72)
print(f"⟶ SCHEMA патч на {dec.target_field}")
print("━" * 72)
for k in ("value", "unit", "currency", "status", "confidence", "source", "source_ref"):
    b, a = before_param.get(k), after_param.get(k)
    mark = "·" if b == a else "✱"
    print(f"  {mark} {k:12s}  {b!r}  →  {a!r}")
if after_param.get("source_refs"):
    print(f"  source_refs ({len(after_param['source_refs'])}):")
    for ref in after_param["source_refs"]:
        print(f"    - {ref}")

# 3c. куда дальше
print()
print(f"  last_observation: {sa.get('last_observation')!r}")
print(f"  next-to-run:      {state_after_search.next}")

# %% [markdown]
# ## 12. Глубже: где теряется WEB-атрибуция
#
# В шаге 3 мы увидели аномалию: `source='USER'`, `source_ref='planner:user_answer'`,
# `source_refs=[]` — хотя search-subagent точно сходил в веб (9 LLM-инвокаций
# и 58 секунд это явно не подстановка дефолта).
#
# Гипотеза, подтверждённая чтением кода:
#
# 1. **`FieldEvidence` имеет дефолт `source = SourceType.USER`**
#    (см. `planner/schema.py:43`).
# 2. **`_finish_to_evidence(args)` в `search/agent.py:527` не выставляет `source`** —
#    собирает `FieldEvidence(value=..., unit=..., confidence=..., note=...)`,
#    а `source` остаётся дефолтным `USER`.
# 3. **`merge_evidence` в `planner/schema_adapter.py:211` для `source==USER`**
#    подставляет `source_ref='planner:user_answer'` и пустой `source_refs=[]`.
#
# Итог: атрибуция к веб-источникам теряется ещё ДО входа в `_merge_evidence_into_state`.
# Самой схеме не от чего отличать web-evidence от user-answer.
#
# Проверим эмпирически: вызовем `search_field` напрямую (без графа) и распечатаем
# сырой `FieldEvidence` со всеми полями. Если `evidence.source == SourceType.USER`
# при отработавшем web-поиске — гипотеза подтверждена.

# %%
from venturescope.search import search_field
from venturescope.ui.settings_panel import build_session_budget

print("⚙ вызываю search_field напрямую, чтобы увидеть СЫРОЙ FieldEvidence…")
t0 = time.time()
raw_evidence, raw_telem = search_field(
    target_field=dec.target_field,
    idea=state_before_search.values["idea"],
    conversation_context=None,
    measurement_spec=dec.search_query,
    budget=build_session_budget(),
)
elapsed = time.time() - t0
print(f"⚙ search_field вернулся за {elapsed:.1f} сек\n")

print("━" * 72)
print("RAW FieldEvidence (что search-subagent возвращает планнеру)")
print("━" * 72)
if raw_evidence is None:
    print("  (None — техническая ошибка)")
else:
    for k, v in raw_evidence.model_dump().items():
        mark = "⚠" if k in ("source", "source_url", "contributing_sources") else "·"
        print(f"  {mark} {k:20s} = {v!r}")

print()
print("━" * 72)
print("Telemetry")
print("━" * 72)
for k, v in raw_telem.model_dump().items():
    print(f"  · {k:25s} = {v!r}")

print()
if raw_evidence is not None and raw_evidence.source.value == "WEB":
    print("✓ Fix применён в `_finish_to_evidence`:")
    print(f"     source              = {raw_evidence.source.value}")
    print(f"     source_url          = {raw_evidence.source_url}")
    print(f"     contributing_sources= {len(raw_evidence.contributing_sources)} шт.")
elif raw_evidence is not None and raw_evidence.source.value == "USER":
    print("✗ ВСЁ ЕЩЁ source=USER. Возможно, kernel не подхватил правку в src/")
    print("  (Restart kernel и перезапусти секции 8+12).")
else:
    print("→ непредвиденное состояние — смотрим выше.")

# %% [markdown]
# ## 12.5 Fix: правка prompt'а планнера — не цеплять location/currency к rate-метрикам
#
# Шаг 5 показал, что планнер автоматически прицепляет «in Serbia priced in EUR»
# даже к country-independent метрикам (`monthly_churn_rate`), что сужает
# поисковую выдачу до слабых локализованных страниц и приводит к
# `low confidence`.
#
# **Источник проблемы** — в `planner/prompts.py` в `planner_prompt` стояла
# жёсткая инструкция:
#
# > "The query MUST EXPLICITLY contain BOTH the country/region AND the currency
# > code — never omit either."
#
# **Правка**: разделили на два случая:
#
# - **(a) монетарные/локационно-зависимые поля** (зарплаты, аренда, цены, CAC,
#   capex, налоги) — country + currency обязательны;
# - **(b) rate/ratio/percentage поля** (churn, conversion, retention, growth) —
#   country и currency **опускаются**, query идёт по `<topic> for <industry>`.
#
# Чтобы фикс применился в текущем kernel'е — перезагружаем модули.
# **Важно**: уже скомпилированный `debug_graph` держит ссылку на старый
# `planner.agent`, поэтому после reload'а нужно либо пересобрать граф,
# либо рестартнуть kernel и переcеять `start_pstate`. Здесь делаем второе
# для чистоты эксперимента.

# %%
import importlib

from venturescope.planner import agent as _planner_agent_mod
from venturescope.planner import prompts as _planner_prompts_mod

importlib.reload(_planner_prompts_mod)
importlib.reload(_planner_agent_mod)
print("✓ planner.prompts и planner.agent перезагружены.\n")

# Проверка, что новый текст реально в перезагруженном модуле:
src = _planner_prompts_mod.__file__
with open(src) as f:
    body = f.read()
has_new = "RATE / RATIO / PERCENTAGE fields" in body
has_old = "MUST EXPLICITLY contain BOTH" in body
print(f"  новый блок про rate-fields в файле: {has_new}")
print(f"  старая «MUST EXPLICITLY» инструкция: {has_old}  (должно быть False)")

print()
print("⚠ Чтобы реально проверить фикс на нашем сценарии:")
print("  1. Restart kernel.")
print("  2. Прогнать секции 8 → 17, 18 (загрузка start_pstate)")
print("  3. Прогнать секции 9 → 11 (steps 1-3: filled price_per_unit)")
print("  4. Прогнать секцию 13 (step 4: новое llm_plan-решение)")
print("     — теперь search_query для monthly_churn_rate должен быть БЕЗ Serbia/EUR.")

# %% [markdown]
# ## 13. Шаг 4: следующий цикл — куда планнер пойдёт дальше
#
# После `search` граф вернулся в `tick` (см. `next-to-run=('tick',)` в шаге 3).
# Дальше идёт стандартный цикл:
#
# ```
# tick → bootstrap_gate → prepare_context → acquisition_gate → llm_plan
# ```
#
# Эти 4 ноды между search'ами — служебные (счётчик итераций, гейты,
# подготовка контекста). Интересна только последняя — `llm_plan`, где LLM
# опять выбирает следующее действие, глядя на обновлённую схему
# (теперь там есть `price_per_unit=3.99 EUR/month`).
#
# Ожидаемо: планнер возьмёт следующее критическое поле — `monthly_churn_rate`
# или `acquisition_cost_per_customer` (в исходном прогоне на seq=11 он
# завершил всю «триаду» price + churn в одном круге).
#
# Логика ячейки: бежим по `stream` и печатаем имя каждой ноды, пока
# не получим обновление от `llm_plan` — на нём останавливаемся и
# показываем новое решение целиком.

# %%
# --- 1. Что в state перед новым циклом ---
state_now = debug_graph.get_state(debug_cfg)
print("━" * 72)
print("⟵ ВХОД  (что планнер видит на старте нового цикла)")
print("━" * 72)
print(f"  next-to-run: {state_now.next}")
print(f"  iterations:  {state_now.values.get('iterations')}")
print(f"  поля, уже заполненные в schema:")


def _show_filled(d, prefix):
    for k, v in d.items():
        if isinstance(v, dict) and v.get("value") is not None:
            u = v.get("unit") or ""
            print(
                f"    · {prefix}{k:30s} = {v['value']!r} {u}  "
                f"(src={v.get('source')!r}, conf={v.get('confidence')})"
            )


_show_filled(state_now.values["schema"]["core"], "core.")
_show_filled(state_now.values["schema"]["revenue_streams"][0], "revenue_streams[0].")
n_att = sum(len(v) for v in state_now.values["attempts"].values())
print(f"  attempts всего: {n_att}")
for field, atts in state_now.values["attempts"].items():
    outcomes = ", ".join(a.outcome for a in atts)
    print(f"    · {field}: {len(atts)}× ({outcomes})")

# --- 2. Шагаем до следующего llm_plan ---
print()
print("━" * 72)
print("⚙ бежим по графу, пока не дойдём до llm_plan…")
print("━" * 72)

t0 = time.time()
path: list[str] = []
for chunk in debug_graph.stream(None, debug_cfg, stream_mode="updates"):
    node_name = next(iter(chunk.keys()))
    path.append(node_name)
    print(f"  • {node_name}")
    if node_name == "llm_plan":
        break

elapsed = time.time() - t0
print(f"\n⚙ путь: {' → '.join(path)}  ({elapsed:.1f} сек)\n")

# --- 3. Новое решение ---
state_next = debug_graph.get_state(debug_cfg)
new_dec = state_next.values.get("decision")
print("━" * 72)
print("⟶ Новое решение от llm_plan")
print("━" * 72)
print(_fmt_decision(new_dec, indent="    "))
print()
print(f"  decision_origin: {state_next.values.get('decision_origin')!r}")
print(f"  next-to-run:     {state_next.next}")
print(f"  iterations:      {state_next.values.get('iterations')}")
if new_dec is not None and new_dec.reasoning:
    print(f"\n  reasoning (LLM): {new_dec.reasoning!r}")

# %% [markdown]
# ## 14. Параметры поиска — игровая площадка
#
# Перед запуском search-ноды можно крутить настройки и смотреть, как
# меняется результат для одного и того же поля. Самые интересные
# (см. `SearchSettings` в `search/config.py`):
#
# - `agent_model` — strong LLM (агентский loop + reduce-step, выбор primary)
# - `weak_model` — weak LLM (map-step: извлечение из каждой страницы)
# - `adk_model` — Google grounded-search (даёт исходный список URL'ов)
# - `max_tool_calls` — лимит tool-вызовов внутри одного `search_field`
# - `enable_cache` — `False` → каждый поиск с нуля, в обход Postgres-кэша
# - `TOP_K` (код-константа в `subsearch.py:64`) — сколько страниц
#   fetch'ить + map'ить в каждом sub_search'е. Маленький TOP_K = слабая
#   триангуляция = чаще `low confidence` (как у нас вышло с churn rate).
#
# Эта ячейка крутит search **в обход графа** — вызывает `search_field`
# напрямую с заданным target. Graph state не трогается, можно запускать
# многократно с разными knobs и сравнивать. Меняй значения в блоке
# `─── KNOBS ───` и перезапускай.

# %%
import os

from venturescope.search import config as _search_cfg_mod
from venturescope.search import public as _search_pub_mod
from venturescope.search import subsearch as _subsearch_mod

# ─── KNOBS — крути значения ниже и перезапускай ячейку ───────────────────
KNOB_AGENT_MODEL = "gpt-4o"                  # strong LLM (reduce)
KNOB_WEAK_MODEL = "gpt-4o-mini"              # weak LLM (map)
KNOB_ADK_MODEL = "gemini-3.5-flash"          # Google grounded search
KNOB_MAX_TOOL_CALLS = 9                      # лимит tool-calls
KNOB_ENABLE_CACHE = False                    # False = свежий поиск
KNOB_TOP_K = 3                               # страниц fetch+map per sub_search

KNOB_TARGET_FIELD = "customer_dynamics.monthly_churn_rate"
KNOB_SEARCH_QUERY = "mobile app subscription monthly churn rate"
# ─────────────────────────────────────────────────────────────────────────

# Применяем env-настройки и сбрасываем lru_cache в config
os.environ["VENTURESCOPE_SEARCH_AGENT_MODEL"] = KNOB_AGENT_MODEL
os.environ["VENTURESCOPE_SEARCH_WEAK_MODEL"] = KNOB_WEAK_MODEL
os.environ["VENTURESCOPE_SEARCH_ADK_MODEL"] = KNOB_ADK_MODEL
os.environ["VENTURESCOPE_SEARCH_MAX_TOOL_CALLS"] = str(KNOB_MAX_TOOL_CALLS)
os.environ["VENTURESCOPE_SEARCH_ENABLE_CACHE"] = "true" if KNOB_ENABLE_CACHE else "false"
_search_cfg_mod.get_search_settings.cache_clear()
# TOP_K — модульная константа, читается lazy → достаточно перезаписать
_subsearch_mod.TOP_K = KNOB_TOP_K

_idea = debug_graph.get_state(debug_cfg).values["idea"]

print(
    f"⚙ knobs: cache={KNOB_ENABLE_CACHE}  TOP_K={KNOB_TOP_K}  "
    f"max_tool_calls={KNOB_MAX_TOOL_CALLS}\n"
    f"          agent={KNOB_AGENT_MODEL}  weak={KNOB_WEAK_MODEL}  adk={KNOB_ADK_MODEL}"
)
print(f"⚙ target: {KNOB_TARGET_FIELD!r}")
print(f"⚙ query:  {KNOB_SEARCH_QUERY!r}\n")

t0 = time.time()
exp_ev, exp_tel = _search_pub_mod.search_field(
    target_field=KNOB_TARGET_FIELD,
    idea=_idea,
    measurement_spec=KNOB_SEARCH_QUERY,
)
print(f"⚙ {time.time() - t0:.1f} сек\n")

print("━" * 72)
print("РЕЗУЛЬТАТ")
print("━" * 72)
if exp_ev is None:
    print(f"  FieldEvidence = None (технический сбой: {exp_tel.error})")
else:
    print(f"  value:                {exp_ev.value!r}")
    print(f"  unit:                 {exp_ev.unit!r}")
    print(f"  confidence:           {exp_ev.confidence!r}  ← low → отклоняется merge'ом")
    print(f"  source:               {exp_ev.source.value!r}")
    print(f"  source_url:           {exp_ev.source_url!r}")
    print(f"  contributing_sources: {len(exp_ev.contributing_sources)} шт.")
    for cs in exp_ev.contributing_sources:
        print(f"     - {cs.domain}: value={cs.value} {cs.unit or ''}")
    print(f"  note:                 {exp_ev.note!r}")

print()
print("━" * 72)
print("TELEMETRY")
print("━" * 72)
print(f"  wall_s:            {exp_tel.wall_s}")
print(f"  n_searches:        {exp_tel.n_searches}")
print(f"  n_searches_cached: {exp_tel.n_searches_cached}")
print(f"  n_tool_calls:      {exp_tel.n_tool_calls}")
print(f"  finish_reason:     {exp_tel.finish_reason}")
print(f"  llm_calls:         {exp_tel.llm_calls}")

# %% [markdown]
# ## 15. Шаг 5: `decision_policy → search` для `monthly_churn_rate`
#
# Сейчас в state записано решение «search → monthly_churn_rate». Прогоняем
# одну ячейку через **две ноды**: `decision_policy` (стандартно пропустит
# без изменений — поле web-searchable, та же логика, что и для price)
# и `search` (реальный поход в веб для churn rate).
#
# В оригинальном прогоне на seq=11 для `monthly_churn_rate` нашлось
# **5.0 %** с `confidence=high` от `adapty.io`. Сейчас увидим, на каком
# источнике остановится наш re-run.

# %%
state_before = debug_graph.get_state(debug_cfg)
target = state_before.values["decision"].target_field
print(f"⟵ next-to-run: {state_before.next}")
print(f"  цель:         {target}")
print(f"  search_query: {state_before.values['decision'].search_query!r}\n")

print("━" * 72)
print("⚙ бежим до конца search-ноды…")
print("━" * 72)
t0 = time.time()
path: list[str] = []
for chunk in debug_graph.stream(None, debug_cfg, stream_mode="updates"):
    node_name = next(iter(chunk.keys()))
    path.append(node_name)
    print(f"  • {node_name}")
    if node_name == "search":
        break
elapsed = time.time() - t0
print(f"\n⚙ путь: {' → '.join(path)}  ({elapsed:.1f} сек)\n")

state_after = debug_graph.get_state(debug_cfg)

# attempts для нашего поля
print("━" * 72)
print(f"⟶ ATTEMPTS[{target}]")
print("━" * 72)
for att in state_after.values["attempts"].get(target, []):
    print(f"  iter={att.iteration}  action={att.action!r}  outcome={att.outcome!r}")
    print(f"    query: {att.query_or_question!r}")
    print(f"    note:  {att.note!r}")
    if att.source_urls:
        for url in att.source_urls:
            print(f"    src:   {url}")

# schema patch на target_field
print()
print("━" * 72)
print(f"⟶ SCHEMA патч на {target}")
print("━" * 72)
before_param = _resolve_path(state_before.values["schema"], target)
after_param = _resolve_path(state_after.values["schema"], target)
for k in ("value", "unit", "currency", "status", "confidence", "source", "source_ref"):
    b, a = before_param.get(k), after_param.get(k)
    mark = "·" if b == a else "✱"
    print(f"  {mark} {k:12s}  {b!r}  →  {a!r}")
if after_param.get("source_refs"):
    print(f"  source_refs ({len(after_param['source_refs'])}):")
    for ref in after_param["source_refs"]:
        print(f"    - {ref}")

print()
print(f"  next-to-run: {state_after.next}")
print(f"  iterations:  {state_after.values.get('iterations')}")
