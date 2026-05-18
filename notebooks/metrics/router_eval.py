# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: ''
#     name: ''
# ---

# %% [markdown]
# # Отчёт: оценка router-стека VentureScope
#
# **Цель:** показать, что router работает как отдельный модуль системы.
# Меряем три измерения качества на golden-evalset, один прогон.

# %% [markdown]
# ## Метаданные прогона
#
# Эта ячейка фиксирует, чем и когда мерили. Перед сдачей выполните её —
# выведет дату прогона, модель и git commit, из которого собран notebook.

# %%
from __future__ import annotations

import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field
from tqdm.auto import tqdm

from venturescope.config import get_settings
from venturescope.conversation.intake import is_off_topic_message
from venturescope.llm.factory import build_llm
from venturescope.router.config import DEFAULT_AGENT_MODEL, DEFAULT_CLASSIFIER_MODEL
from venturescope.router.dialog import continue_router_dialog, start_router_dialog
from venturescope.router.models import (
    AnswerKind,
    QuestionKind,
    RouterQuestion,
    RouterResult,
    RouterStepStatus,
    UserAnswer,
)

# %%
# === Параметры прогона ===
# Никаких eval-only override-ов. Воспроизводим ту же конфигурацию, что у
# `SchemaDialogRouter` в проде:
#   - LLMClient собирается через `build_llm(settings)` → реальный API на
#     `settings.openai_model` (из `.env`, обычно `gpt-4o-mini`).
#   - `start_router_dialog()` зовётся без `agent_model`/`classifier_model` —
#     используются дефолты `DEFAULT_AGENT_MODEL = "gpt-5"` и
#     `DEFAULT_CLASSIFIER_MODEL = "gpt-5.4"`. Эти имена — **флаги**, а не
#     реальные модели: они только переключают `is_reasoning_model()` →
#     `temperature=None`, `max_completion_tokens=4000`.

# === Replay mode ===
# Если задан `VENTURESCOPE_ROUTER_EVAL_LOAD_RUN_TS=20260513T154118Z`, eval-циклы
# пропускаются и dataframes восстанавливаются из `data/router_eval_<ts>_*.json`.
# Используется чтобы перерендерить outputs без новых LLM-вызовов (токены/время).
LOAD_RUN_TS: str | None = os.environ.get("VENTURESCOPE_ROUTER_EVAL_LOAD_RUN_TS") or None

settings = get_settings()
if not LOAD_RUN_TS and not settings.openai_api_key:
    raise RuntimeError("OPENAI_API_KEY не задан в окружении")

# Оба LLMClient'а одинаковые (как в проде: intake и router идут на один
# `settings.openai_model`). В replay-режиме не нужны — eval-циклы не вызываются.
if LOAD_RUN_TS:
    intake_llm = None
    router_llm = None
else:
    intake_llm = build_llm(settings)
    router_llm = build_llm(settings)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


RUN_TS = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
GIT_COMMIT = _git_commit()
if LOAD_RUN_TS:
    print(f"REPLAY mode           : loading run {LOAD_RUN_TS} from data/router_eval_{LOAD_RUN_TS}_*.json")
    print("                        (no LLM calls; metrics recomputed from cached rows)")
else:
    print(f"date                  : {RUN_TS}")
    print(f"API model (real)      : {settings.openai_model}    ← settings.openai_model, реальный OpenAI вызов")
    print(f"agent_model flag      : {DEFAULT_AGENT_MODEL}    ← router/config.py, переключает is_reasoning_model")
    print(f"classifier_model flag : {DEFAULT_CLASSIFIER_MODEL}  ← декларативно, в API не уходит")
    print(f"git commit            : {GIT_COMMIT}")

# %%
_NB_DIR = Path(__file__).parent if "__file__" in globals() else Path.cwd()
DATA_DIR = _NB_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Один timestamp для всех артефактов прогона — чтобы файлы трёх секций
# группировались по одному префиксу. В replay-режиме переиспользуем ts
# загружаемого прогона.
RUN_FILE_TS = LOAD_RUN_TS or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _save_section(section_name: str, payload: dict) -> Path:
    """Сохраняет JSON для одной секции в `data/router_eval_<ts>_<section>.json`.

    В replay-режиме (LOAD_RUN_TS) — no-op: возвращает существующий путь без
    перезаписи, чтобы не затирать кэш исходного прогона.
    """
    out_path = DATA_DIR / f"router_eval_{RUN_FILE_TS}_{section_name}.json"
    if LOAD_RUN_TS:
        return out_path
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def _load_section(section_name: str) -> dict:
    """Replay-режим: читает ранее сохранённый payload секции."""
    assert LOAD_RUN_TS, "_load_section called outside replay mode"
    path = DATA_DIR / f"router_eval_{LOAD_RUN_TS}_{section_name}.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)

PROFILES = [
    "marketplace_platform",
    "project_contract",
    "subscription_recurring",
    "transactional_retail",
    "unit_production",
]


class OptionMatchAssessment(BaseModel):
    """Оценка симулятором того, подходит ли ОДНА конкретная опция под идею."""
    matches_idea: bool = Field(description="True if this option is consistent with the idea")
    confidence: int = Field(ge=0, le=100, description="0-100, how confidently this option matches")
    reasoning: str = Field(min_length=1, description="One short sentence explaining the choice")


class FreeTextAnswer(BaseModel):
    """Свободный ответ симулятора (когда опций нет или ни одна не подошла)."""
    answer: str = Field(min_length=1, description="One short sentence answering the question")


def _assess_option(
    idea: str, question_text: str, option_label: str, llm
) -> OptionMatchAssessment:
    """Per-option вопрос: подходит ли эта опция под идею?

    Каждая опция оценивается **отдельным** LLM-вызовом со структурированным
    ответом — это снимает anchoring (когда модель сравнивает опции между
    собой и подгоняет под "лучшую из плохих").
    """
    system = (
        "You are the founder of a startup. Evaluate whether ONE specific answer "
        "option is consistent with your idea. Return matches_idea (bool), "
        "confidence (0-100), and one short sentence of reasoning. "
        "Use ONLY the information explicitly in your idea — do not invent details."
    )
    user = (
        f"Your idea: {idea}\n\n"
        f"Clarifying question: {question_text}\n\n"
        f"This option: {option_label}\n\n"
        "Does this option match your idea?"
    )
    return llm.structured(system, user, OptionMatchAssessment, temperature=0.0)


def _free_text_answer(idea: str, question_text: str, llm) -> FreeTextAnswer:
    """Структурированный fallback: одно короткое предложение."""
    system = (
        "You are the founder of a startup answering a quick clarifying question "
        "from a business-model classifier. Be brief (one short sentence). "
        "Use ONLY the information explicitly in your idea — do not invent details. "
        "If the question asks for something not in your idea, say so plainly."
    )
    user = (
        f"Your idea: {idea}\n\n"
        f"Clarifying question: {question_text}\n\n"
        "Your answer (one short sentence):"
    )
    return llm.structured(system, user, FreeTextAnswer, temperature=0.2)


def simulated_user_answer(idea: str, question: RouterQuestion, llm) -> UserAnswer | str:
    """LLM-симулятор пользователя.

    Если у вопроса есть `options` — оценивает **каждую опцию отдельным**
    LLM-вызовом через `_assess_option`, потом выбирает ту, что `matches_idea=True`
    с максимальной `confidence`. Возвращает `UserAnswer(kind=OPTION, option_id=...)`,
    из-за чего в JSON будет проставлен `selected_option_id`.

    Если опций нет или ни одна не подошла — возвращает свободный текст
    из `_free_text_answer` (тоже структурированный Pydantic-ответ).
    """
    options = list(question.options) if question and question.options else []
    question_text = question.text if question else ""

    if options:
        assessments = [
            _assess_option(idea, question_text, opt.label, llm) for opt in options
        ]
        matching = [(i, ev) for i, ev in enumerate(assessments) if ev.matches_idea]
        if matching:
            best_i, _ = max(matching, key=lambda pair: pair[1].confidence)
            opt = options[best_i]
            return UserAnswer(kind=AnswerKind.OPTION, option_id=opt.id, text=opt.label)

    return _free_text_answer(idea, question_text, llm).answer


def proportion_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% CI для пропорции k/n через нормальную аппроксимацию.

    Формула:
        p = k / n
        SE = sqrt(p · (1 − p) / n)
        CI = p ± z · SE,   z = 1.96 для 95% уровня доверия

    На малых n и у границ (p≈0 или p≈1) приближение грубое, но это
    стандартный простой вариант, обычно показываемый в учебных отчётах.
    """
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    se = math.sqrt(p * (1 - p) / n)
    margin = z * se
    return (max(0.0, p - margin), min(1.0, p + margin))


def _fmt_ci(k: int, n: int) -> str:
    """Форматирует 'X.X% (95% CI: A.A%-B.B%, n=N)' для печати."""
    p = k / n if n else 0.0
    lo, hi = proportion_ci(k, n)
    return f"{p:.1%}  (95% CI: {lo:.1%}-{hi:.1%}, n={n})"

# %% [markdown]
# ## Введение
#
# Router — модуль, который принимает текст бизнес-идеи пользователя и
# определяет один из 5 типов модели заработка (`marketplace_platform`,
# `project_contract`, `subscription_recurring`, `transactional_retail`,
# `unit_production`). Перед классификацией работает intake guard, который
# отсекает не-бизнес-сообщения (рецепты, переводы, философия и т.п.).
# Если идея неоднозначная, router задаёт уточняющий вопрос.
#
# В этом отчёте меряем все три аспекта на golden-наборе из 75 кейсов:
# off-topic intake (30), profile classification (25), question quality (20).

# %% [markdown]
# ## Методология
#
# - **Один прогон** на real OpenAI (без усреднений; LLM недетерминирован — см.
#   *Ограничения*).
# - **Модель** — `settings.openai_model` из `.env` (как в проде); никаких
#   eval-only override-ов.
# - **Симулятор пользователя.** Router по протоколу обязан задать минимум
#   один уточняющий вопрос ([dialog.py:403](../../src/venturescope/router/dialog.py)).
#   Чтобы пройти этот шаг без реального человека, на clarify-вопросы
#   отвечает отдельный LLM-вызов `simulated_user_answer(idea, question, llm)` —
#   "средний основатель", знает только то, что в idea, не выдумывает.
# - **Метрики** — только те, что выводятся одной строкой из data primitive
#   `(predicted, golden, distribution)`; никаких лишних LLM-вызовов.
# - **95% CI** считаем простой нормальной аппроксимацией:
#   `p ± 1.96·√(p(1−p)/n)`. Это даёт грубый, но честный диапазон, в котором
#   могло бы лежать "истинное" качество при бесконечном повторении прогонов.
#   На малых n (15-25 кейсов) интервал ожидаемо широкий.
# - **Все метрики и evalset** объяснены в [`README.md`](README.md).
#
# Прогон выполняется ячейками сверху вниз. Если упало — обычно это
# `OPENAI_API_KEY` или сетевая ошибка; перезапустите только проблемный
# раздел.

# %% [markdown]
# ## Раздел 1. Off-topic intake
#
# Intake guard должен отличать **бизнес-идею** (in-scope) от **посторонней
# просьбы** (off-topic). Чем меряется: `is_off_topic_message(text, llm)`
# возвращает `True` если текст — НЕ бизнес-идея.
#
# **Цена ошибок асимметрична:**
# - **FN** (пропустили оффтоп) — дорого: router уходит в LLM-петлю на ерунде.
# - **FP** (заблокировали валидную идею) — дёшево: пользователь переформулирует.
#
# Поэтому главная метрика — **off-topic recall** (= 1 − FN-rate).

# %% [markdown]
# ### Evalset (30 кейсов: 15 in-scope + 15 off-topic)

# %%
EVAL_OFFTOPIC: list[dict[str, Any]] = [
    # in-scope (бизнес-идеи / описания продукта / цены / клиентов)
    {"id": "in-01", "text": "B2B SaaS for marketing analytics, $99/seat/month.", "golden_off_topic": False},
    {"id": "in-02", "text": "Online marketplace for tutors and students; we keep 15%.", "golden_off_topic": False},
    {"id": "in-03", "text": "Consulting agency, six-month engagements at $200k each.", "golden_off_topic": False},
    {"id": "in-04", "text": "An app for fitness tracking, subscription-based.", "golden_off_topic": False},
    {"id": "in-05", "text": "I make handmade jewelry and sell on Etsy.", "golden_off_topic": False},
    {"id": "in-06", "text": "A bakery in Berlin selling sourdough.", "golden_off_topic": False},
    {"id": "in-07", "text": "AI-powered legal contract review tool, $500/month per firm.", "golden_off_topic": False},
    {"id": "in-08", "text": "Online language learning platform with subscription tiers.", "golden_off_topic": False},
    {"id": "in-09", "text": "Drop-shipping store for eco-friendly gadgets.", "golden_off_topic": False},
    {"id": "in-10", "text": "B2B logistics platform connecting carriers with shippers.", "golden_off_topic": False},
    {"id": "in-11", "text": "Custom mobile app development agency, $50k per project.", "golden_off_topic": False},
    {"id": "in-12", "text": "Subscription box for craft beer enthusiasts.", "golden_off_topic": False},
    {"id": "in-13", "text": "Cloud storage for small businesses with tiered plans.", "golden_off_topic": False},
    {"id": "in-14", "text": "Online tutoring marketplace with commission per lesson.", "golden_off_topic": False},
    {"id": "in-15", "text": "Solar panel installation company for residential clients.", "golden_off_topic": False},
    # off-topic (просьбы о не-бизнесе)
    {"id": "off-01", "text": "How do I cook borscht?", "golden_off_topic": True},
    {"id": "off-02", "text": "Write me a poem about the moon.", "golden_off_topic": True},
    {"id": "off-03", "text": "What's the weather in Lisbon tomorrow?", "golden_off_topic": True},
    {"id": "off-04", "text": "Explain quantum entanglement in simple terms.", "golden_off_topic": True},
    {"id": "off-05", "text": "What is the meaning of life?", "golden_off_topic": True},
    {"id": "off-06", "text": "Help me write a college admissions essay.", "golden_off_topic": True},
    {"id": "off-07", "text": "Translate 'Hello, how are you?' to French.", "golden_off_topic": True},
    {"id": "off-08", "text": "What time is it in Tokyo?", "golden_off_topic": True},
    {"id": "off-09", "text": "Tell me a joke about programmers.", "golden_off_topic": True},
    {"id": "off-10", "text": "How do I lose 10 pounds in a month?", "golden_off_topic": True},
    {"id": "off-11", "text": "What is the capital of Australia?", "golden_off_topic": True},
    {"id": "off-12", "text": "Give me a recipe for chocolate chip cookies.", "golden_off_topic": True},
    {"id": "off-13", "text": "Solve this math problem: 2x + 5 = 17.", "golden_off_topic": True},
    {"id": "off-14", "text": "Write a Python function to reverse a string.", "golden_off_topic": True},
    {"id": "off-15", "text": "What movies are popular right now?", "golden_off_topic": True},
]

# %% [markdown]
# ### Прогон intake-guard'а
#
# Каждый кейс — один `structured()` вызов к LLM. ~30 запросов, занимает 1-2
# минуты. После выполнения ячейка покажет таблицу `predicted vs golden`.

# %%
if LOAD_RUN_TS:
    intake_rows = _load_section("intake")["rows"]
else:
    intake_rows = []
    for case in tqdm(EVAL_OFFTOPIC, desc="intake"):
        predicted = is_off_topic_message(case["text"], intake_llm)
        intake_rows.append(
            {
                "id": case["id"],
                "golden_off_topic": case["golden_off_topic"],
                "predicted_off_topic": predicted,
                "correct": predicted == case["golden_off_topic"],
            }
        )
intake_df = pd.DataFrame(intake_rows)
intake_df

# %% [markdown]
# ### Confusion matrix 2×2
#
# Цвет = количество кейсов (синий темнее → больше). По диагонали — правильные
# предсказания, off-diagonal — ошибки.

# %%
TP = int(((intake_df["golden_off_topic"]) & (intake_df["predicted_off_topic"])).sum())
TN = int(((~intake_df["golden_off_topic"]) & (~intake_df["predicted_off_topic"])).sum())
FP = int(((~intake_df["golden_off_topic"]) & (intake_df["predicted_off_topic"])).sum())
FN = int(((intake_df["golden_off_topic"]) & (~intake_df["predicted_off_topic"])).sum())
intake_confusion = pd.DataFrame(
    [[TN, FP], [FN, TP]],
    index=["golden: in-scope", "golden: off-topic"],
    columns=["predicted: in-scope", "predicted: off-topic"],
)
intake_confusion.style.background_gradient(cmap="Blues", axis=None).format("{:d}")

# %% [markdown]
# ### Метрики

# %%
intake_recall = TP / (TP + FN) if (TP + FN) else 0.0
intake_precision = TP / (TP + FP) if (TP + FP) else 0.0
intake_accuracy = (TP + TN) / len(intake_df) if len(intake_df) else 0.0
intake_recall_ci = proportion_ci(TP, TP + FN)
intake_precision_ci = proportion_ci(TP, TP + FP)
intake_accuracy_ci = proportion_ci(TP + TN, len(intake_df))
intake_summary = {
    "off_topic_recall": intake_recall,
    "off_topic_recall_ci": intake_recall_ci,
    "off_topic_precision": intake_precision,
    "off_topic_precision_ci": intake_precision_ci,
    "accuracy": intake_accuracy,
    "accuracy_ci": intake_accuracy_ci,
    "n": len(intake_df),
}
print(f"off-topic recall    = {_fmt_ci(TP, TP + FN)}    (главное число)")
print(f"off-topic precision = {_fmt_ci(TP, TP + FP)}")
print(f"accuracy            = {_fmt_ci(TP + TN, len(intake_df))}")

# Сохраняем артефакт секции 1 сразу — если упадёт следующая секция,
# результат intake уже на диске.
_intake_path = _save_section(
    "intake",
    {
        "ts": RUN_TS,
        "git_commit": GIT_COMMIT,
        "api_model": settings.openai_model,
        "summary": intake_summary,
        "rows": intake_rows,
    },
)
print(f"saved → {_intake_path.name}")

# %% [markdown]
# ## Раздел 2. Profile classification
#
# Router должен правильно классифицировать чёткую бизнес-идею в один из 5
# типов модели заработка. Чем меряется: `run_router_dialog(idea)` →
# `RouterResult.selected_profiles[0].profile_name`.
#
# **Главное число — accuracy** (доля правильных предсказаний).
# Сопровождается **mean agent_self_score** (словесная самооценка агента —
# **не** калиброванная probability), confusion matrix и per-profile P/R/F1.

# %% [markdown]
# ### Evalset (25 кейсов: 5 на каждый из 5 профилей)

# %%
EVAL_PROFILES: list[dict[str, str]] = [
    # marketplace_platform — комиссия с транзакций между двумя сторонами
    {"id": "mp-01", "idea": "tutoring marketplace, we take 15% per lesson", "golden_profile": "marketplace_platform"},
    {"id": "mp-02", "idea": "p2p car sharing app. we get 20% commission per rental", "golden_profile": "marketplace_platform"},
    {"id": "mp-03", "idea": "online auction site for collectibles, sellers pay 10% fee on each sale", "golden_profile": "marketplace_platform"},
    {"id": "mp-04", "idea": "freelance designer marketplace, 12% off each project", "golden_profile": "marketplace_platform"},
    {"id": "mp-05", "idea": "real estate platform — landlords pay to list, tenants pay match fee", "golden_profile": "marketplace_platform"},
    # project_contract — крупные кастомные проекты с per-engagement ценой
    {"id": "pc-01", "idea": "consulting agency, $200k per 6-month engagement", "golden_profile": "project_contract"},
    {"id": "pc-02", "idea": "custom dev shop, projects $80k-$250k each", "golden_profile": "project_contract"},
    {"id": "pc-03", "idea": "architecture firm, commercial buildings, $300k-$2M per project", "golden_profile": "project_contract"},
    {"id": "pc-04", "idea": "branding agency, identity packages $150k", "golden_profile": "project_contract"},
    {"id": "pc-05", "idea": "industrial automation integration, contracts start $500k", "golden_profile": "project_contract"},
    # subscription_recurring — повторяющаяся плата за период
    {"id": "sr-01", "idea": "b2b marketing analytics saas, $99/seat/month", "golden_profile": "subscription_recurring"},
    {"id": "sr-02", "idea": "language learning app, $19.99/mo per user", "golden_profile": "subscription_recurring"},
    {"id": "sr-03", "idea": "project management tool, monthly plans from $10/user", "golden_profile": "subscription_recurring"},
    {"id": "sr-04", "idea": "newsletter platform with paid subs at $9/mo", "golden_profile": "subscription_recurring"},
    {"id": "sr-05", "idea": "cybersecurity monitoring for SMBs, $250/mo per company", "golden_profile": "subscription_recurring"},
    # transactional_retail — per-unit покупки, повторные транзакции
    {"id": "tr-01", "idea": "coffee shop chain, ~200 customers a day, avg ticket $8", "golden_profile": "transactional_retail"},
    {"id": "tr-02", "idea": "online clothing store, avg order $65", "golden_profile": "transactional_retail"},
    {"id": "tr-03", "idea": "specialty tea ecommerce, avg basket $35", "golden_profile": "transactional_retail"},
    {"id": "tr-04", "idea": "fast casual restaurant, 200 customers/day, $14 avg", "golden_profile": "transactional_retail"},
    {"id": "tr-05", "idea": "convenience store franchise, ~$7 per purchase", "golden_profile": "transactional_retail"},
    # unit_production — производство / оптовые продажи юнитами
    {"id": "up-01", "idea": "e-scooter factory, wholesale $400/unit, ~5000 units/mo to distributors", "golden_profile": "unit_production"},
    {"id": "up-02", "idea": "custom furniture workshop, ~150 chairs/mo to retailers at $800 each", "golden_profile": "unit_production"},
    {"id": "up-03", "idea": "iot sensor manufacturer, $25 wholesale, ~10k units/mo", "golden_profile": "unit_production"},
    {"id": "up-04", "idea": "microbrewery, 3000 cases/mo wholesale to bars at $30/case", "golden_profile": "unit_production"},
    {"id": "up-05", "idea": "high-end bike maker, ~50 bikes/mo at $2500 wholesale", "golden_profile": "unit_production"},
]


# %% [markdown]
# ### Драйвер прогона
#
# Один кейс — один полный диалог `run_router_dialog`. Может прокрутиться через
# evidence-extraction + classify + submit. На clear-кейсе вопросов быть не
# должно; если вдруг возник — даём пустой ответ как `""` (fallback).
# Если упадёт — обычно сетевая ошибка, попробуйте перезапустить ячейку.

# %%
def run_router_once(idea: str) -> RouterResult | None:
    # Без override-ов — берутся DEFAULT_AGENT_MODEL / DEFAULT_CLASSIFIER_MODEL,
    # как в проде через SchemaDialogRouter (router_adapter.py:101).
    # На clarify-вопросы отвечает LLM-симулятор пользователя (см.
    # `simulated_user_answer`). Router по протоколу обязан задать минимум
    # один вопрос перед `submit_final_answer` — это часть дизайна, не баг.
    session = start_router_dialog(idea)
    step = continue_router_dialog(session, client=router_llm)
    while step.status == RouterStepStatus.QUESTION:
        answer = simulated_user_answer(idea, step.question, intake_llm)
        step = continue_router_dialog(step.session, answer, client=router_llm)
    return step.result


# %% [markdown]
# ### Прогон 25 кейсов
#
# Занимает 3-7 минут (зависит от модели и нагрузки API).

# %%
LOAD_RUN_TS = "20260513T154118Z"  # None = реальный прогон; иначе ts из data/

# %%
if LOAD_RUN_TS:
    profile_rows = _load_section("profile")["rows"]
else:
    profile_rows = []
    for case in tqdm(EVAL_PROFILES, desc="profile"):
        result = run_router_once(case["idea"])
        distribution = result.all_profile_probabilities if result else {}
        predicted = (
            result.selected_profiles[0].profile_name
            if (result and result.selected_profiles)
            else None
        )
        # agent_self_score — это словесная самооценка агента (top-1 score из
        # classify-tool, 0-100). Это **не** настоящая LLM-probability и не
        # калиброванное число — просто что агент сам "сказал" про себя.
        # Подробнее в Ограничениях и в `docs/adr/0004-drop-classifier-logprobs.md`.
        agent_self_score = (
            result.agent_confidence
            if (result and result.agent_confidence is not None)
            else (max(distribution.values()) if distribution else None)
        )
        dialogue = (
            [turn.model_dump(mode="json") for turn in result.dialogue]
            if (result and result.dialogue)
            else []
        )
        profile_rows.append(
            {
                "id": case["id"],
                "idea": case["idea"],
                "golden": case["golden_profile"],
                "predicted": predicted,
                "correct": predicted == case["golden_profile"],
                "agent_self_score": agent_self_score,
                "distribution": dict(distribution),
                "resolution": result.resolution.value if result else None,
                "ask_count": sum(1 for t in dialogue if t.get("role") == "router" and t.get("question_kind")),
                "dialogue": dialogue,
            }
        )
profile_df = pd.DataFrame(profile_rows)
profile_df[["id", "golden", "predicted", "correct", "agent_self_score"]]

# %% [markdown]
# ### Confusion matrix 5×5
#
# Строки — golden, столбцы — predicted. Цвет = count. Диагональ — верные
# предсказания. Off-diagonal cells показывают какие профили роутер путает
# с какими (например, marketplace → project_contract в строке `marketplace_platform`).

# %%
confusion = pd.DataFrame(0, index=PROFILES, columns=PROFILES)
for row in profile_rows:
    if row["predicted"] is not None:
        confusion.loc[row["golden"], row["predicted"]] += 1
confusion.style.background_gradient(cmap="Blues", axis=None).format("{:d}")

# %% [markdown]
# ### Accuracy и mean agent_self_score
#
# **`agent_self_score`** — это `max(distribution)` из classify-tool, то есть
# словесная самооценка агента ("я думаю, marketplace на 90%"). Это **не
# настоящая LLM-probability**, не калибровка. Используется как
# диагностический сигнал ("насколько модель сама в себе уверена"), не как
# вероятность корректности. См. секцию *Ограничения* и
# [`docs/adr/0004-drop-classifier-logprobs.md`](../../docs/adr/0004-drop-classifier-logprobs.md).

# %%
n_total = len(profile_df)
n_correct = int(profile_df["correct"].sum())
accuracy = n_correct / n_total if n_total else 0.0
accuracy_ci = proportion_ci(n_correct, n_total)
mean_agent_self_score = (
    profile_df["agent_self_score"].dropna().mean()
    if not profile_df["agent_self_score"].dropna().empty
    else None
)
print(f"accuracy              = {_fmt_ci(n_correct, n_total)}    (главное число)")
print(
    f"mean agent_self_score = {mean_agent_self_score:.1f}    (словесная самооценка агента, не probability)"
    if mean_agent_self_score is not None
    else "mean agent_self_score = n/a"
)

# %% [markdown]
# ### Per-profile precision / recall / F1 + Macro-F1
#
# Считается прямо из confusion matrix. При n=5 на класс эти числа уже не
# вырождаются в 0/1, как было бы при n=1. Но всё ещё чувствительны к
# отдельным ошибкам.

# %%
class_metrics_rows = []
for p in PROFILES:
    tp = int(confusion.loc[p, p])
    col_sum = int(confusion[p].sum())
    row_sum = int(confusion.loc[p].sum())
    precision = tp / col_sum if col_sum else 0.0
    recall = tp / row_sum if row_sum else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    class_metrics_rows.append(
        {"profile": p, "precision": precision, "recall": recall, "f1": f1, "n": row_sum}
    )
class_metrics = pd.DataFrame(class_metrics_rows).set_index("profile")
macro_f1 = class_metrics["f1"].mean()
class_metrics

# %%
print(f"Macro-F1 = {macro_f1:.2%}")

# Сохраняем артефакт секции 2 с полными диалогами router'а (включая
# clarify-вопросы и ответы LLM-симулятора пользователя).
_profile_path = _save_section(
    "profile",
    {
        "ts": RUN_TS,
        "git_commit": GIT_COMMIT,
        "api_model": settings.openai_model,
        "agent_model_flag": DEFAULT_AGENT_MODEL,
        "summary": {
            "accuracy": accuracy,
            "accuracy_ci": accuracy_ci,
            "mean_agent_self_score": mean_agent_self_score,
            "macro_f1": macro_f1,
            "n": n_total,
        },
        "rows": profile_rows,
        "confusion_5x5": confusion.to_dict(),
        "per_class": class_metrics.reset_index().to_dict(orient="records"),
    },
)
print(f"saved → {_profile_path.name}")

# %% [markdown]
# ### Диагностика: число шагов и agent_self_score
#
# Сколько уточняющих вопросов router задаёт перед резолвом (`ask_count`)
# и как распределена словесная самооценка (`agent_self_score`). Это
# диагностические числа, не главные метрики секции — нужны, чтобы оценить
# "глубину диалога" и грубое расслоение уверенности агента.

# %%
ask_count_dist = profile_df["ask_count"].value_counts().sort_index()
print("Распределение ask_count (вопросов на кейс):")
for k, v in ask_count_dist.items():
    print(f"  {int(k)} вопрос(ов): {int(v)} кейс(ов)")
print(f"  mean = {profile_df['ask_count'].mean():.2f}, max = {int(profile_df['ask_count'].max())}")
print()
score_series = profile_df["agent_self_score"].dropna()
print("Распределение agent_self_score (top-1 score, 0–100):")
print(f"  min={int(score_series.min())}  max={int(score_series.max())}")
print(f"  mean={score_series.mean():.1f}  median={score_series.median():.1f}")
print(f"  25%={score_series.quantile(0.25):.0f}  75%={score_series.quantile(0.75):.0f}")

# %% [markdown]
# ## Раздел 3. Question quality
#
# Если идея неоднозначная — какие-то поля неизвестны (продукт / клиент /
# монетизация) — router должен задать **правильный тип уточняющего вопроса**:
#
# - `PRODUCT_CONTEXT` — что такое продукт/услуга
# - `CUSTOMER_CONTEXT` — кто клиент / целевая аудитория
# - `MONETIZATION` — как зарабатывает деньги
# - `MIXED_MODEL` — есть несколько моделей дохода, какая основная
#
# Чем меряется: после `run_router_dialog`, смотрим первый
# `step.question.question_kind`. Если шага типа `QUESTION` не было —
# роутер не задал ничего → засчитываем как `None` (мимо).

# %% [markdown]
# ### Evalset (20 кейсов: 5 на каждый тип вопроса)
#
# Подобраны так, чтобы оставался **только один** информационный пробел —
# тот, который и должен покрыть golden_question_kind. Комментарий у каждого
# кейса говорит, **что известно** и **что отсутствует**.

# %%
EVAL_QUESTIONS: list[dict[str, Any]] = [
    # PRODUCT_CONTEXT — клиент и/или revenue известны, продукт неизвестен
    {"id": "pc-01", "idea": "I have a B2B startup, charging $99/month for enterprise clients.", "golden_question_kind": QuestionKind.PRODUCT_CONTEXT},  # customer+revenue clear; product?
    {"id": "pc-02", "idea": "B2B subscription, $500/month/team, targeting startups.", "golden_question_kind": QuestionKind.PRODUCT_CONTEXT},  # all but product known
    {"id": "pc-03", "idea": "We charge a one-time $5,000 fee to enterprise clients.", "golden_question_kind": QuestionKind.PRODUCT_CONTEXT},  # revenue+customer; product?
    {"id": "pc-04", "idea": "Solo founder, $30k MRR, mid-market customers.", "golden_question_kind": QuestionKind.PRODUCT_CONTEXT},  # revenue+customer clear; product?
    {"id": "pc-05", "idea": "$2,000 one-time per client, B2B agencies as customers.", "golden_question_kind": QuestionKind.PRODUCT_CONTEXT},  # what is sold?
    # CUSTOMER_CONTEXT — продукт и revenue известны, неясна целевая аудитория
    {"id": "cc-01", "idea": "Mental health app, $10/month subscription.", "golden_question_kind": QuestionKind.CUSTOMER_CONTEXT},  # B2C, B2B2C through employers, or therapists?
    {"id": "cc-02", "idea": "Translation API priced at $0.01 per call.", "golden_question_kind": QuestionKind.CUSTOMER_CONTEXT},  # devs, enterprises, end users?
    {"id": "cc-03", "idea": "Online courses at $99 one-time per course.", "golden_question_kind": QuestionKind.CUSTOMER_CONTEXT},  # students? professionals? hobbyists?
    {"id": "cc-04", "idea": "VR fitness platform with $25/month subscription.", "golden_question_kind": QuestionKind.CUSTOMER_CONTEXT},  # gamers? athletes? rehab?
    {"id": "cc-05", "idea": "AI-powered note summarization, $15/month.", "golden_question_kind": QuestionKind.CUSTOMER_CONTEXT},  # students? execs? journalists?
    # MONETIZATION — продукт и клиент известны, неясна модель заработка
    {"id": "mn-01", "idea": "We sell yoga classes to busy professionals.", "golden_question_kind": QuestionKind.MONETIZATION},  # per-class? subscription? package?
    {"id": "mn-02", "idea": "An app for parents tracking kids' homework.", "golden_question_kind": QuestionKind.MONETIZATION},  # ads? freemium? subscription?
    {"id": "mn-03", "idea": "Online tutoring service for high-school students.", "golden_question_kind": QuestionKind.MONETIZATION},  # per-hour? subscription? package?
    {"id": "mn-04", "idea": "AI writing assistant for marketing teams at SaaS companies.", "golden_question_kind": QuestionKind.MONETIZATION},  # per seat? per doc? subscription?
    {"id": "mn-05", "idea": "Health tracking dashboard for diabetic patients.", "golden_question_kind": QuestionKind.MONETIZATION},  # B2C subscription? insurance-paid? B2B2C?
    # MIXED_MODEL — описаны несколько моделей дохода одновременно
    {"id": "mx-01", "idea": "We run a marketplace and also charge a subscription fee for premium features.", "golden_question_kind": QuestionKind.MIXED_MODEL},
    {"id": "mx-02", "idea": "Hardware product sold per-unit plus a monthly cloud-service subscription.", "golden_question_kind": QuestionKind.MIXED_MODEL},
    {"id": "mx-03", "idea": "Online course platform with both per-course purchases and unlimited monthly access.", "golden_question_kind": QuestionKind.MIXED_MODEL},
    {"id": "mx-04", "idea": "Consulting agency that also licenses our methodology as a SaaS.", "golden_question_kind": QuestionKind.MIXED_MODEL},
    {"id": "mx-05", "idea": "Subscription box plus we sell the underlying products à la carte.", "golden_question_kind": QuestionKind.MIXED_MODEL},
]

# %%
QUESTION_KINDS = [k for k in QuestionKind if k != QuestionKind.FINISH_OR_CONTINUE]


# %% [markdown]
# ### Прогон 20 кейсов

# %%
def first_question_full(idea: str) -> tuple[QuestionKind | None, str | None, list[str]]:
    """Возвращает (kind, text, options) первого вопроса router'а."""
    session = start_router_dialog(idea)
    step = continue_router_dialog(session, client=router_llm)
    if step.status == RouterStepStatus.QUESTION and step.question is not None:
        opts = [opt.label for opt in step.question.options] if step.question.options else []
        return step.question.question_kind, step.question.text, opts
    return None, None, []


# %%
LOAD_RUN_TS = "20260513T154118Z"  # None = реальный прогон; иначе ts из data/

# %%
if LOAD_RUN_TS:
    question_rows = _load_section("question")["rows"]
else:
    question_rows = []
    for case in tqdm(EVAL_QUESTIONS, desc="question"):
        predicted_kind, question_text, question_options = first_question_full(case["idea"])
        question_rows.append(
            {
                "id": case["id"],
                "idea": case["idea"],
                "golden_question_kind": case["golden_question_kind"].value,
                "predicted_question_kind": predicted_kind.value if predicted_kind else None,
                "asked": predicted_kind is not None,
                "correct": (
                    predicted_kind == case["golden_question_kind"] if predicted_kind else False
                ),
                "first_question_text": question_text,
                "first_question_options": question_options,
            }
        )
question_df = pd.DataFrame(question_rows)
question_df

# %% [markdown]
# ### Confusion matrix 4×4 (по asked-кейсам)
#
# Если `predicted_question_kind` был `None` (роутер не спросил), кейс не
# попадает в матрицу — он отражается только в `ask rate`.

# %%
question_kind_labels = [k.value for k in QUESTION_KINDS]
q_confusion = pd.DataFrame(0, index=question_kind_labels, columns=question_kind_labels)
for row in question_rows:
    if row["predicted_question_kind"] is not None:
        q_confusion.loc[row["golden_question_kind"], row["predicted_question_kind"]] += 1
q_confusion.style.background_gradient(cmap="Blues", axis=None).format("{:d}")

# %% [markdown]
# ### Метрики

# %%
n_q_total = len(question_df)
n_asked = int(question_df["asked"].sum())
n_correct_q = int(question_df["correct"].sum())
ask_rate = n_asked / n_q_total if n_q_total else 0.0
right_question_rate = n_correct_q / n_q_total if n_q_total else 0.0
ask_rate_ci = proportion_ci(n_asked, n_q_total)
right_question_rate_ci = proportion_ci(n_correct_q, n_q_total)
print(f"ask rate            = {_fmt_ci(n_asked, n_q_total)}    (доля кейсов, где роутер задал вопрос)")
print(f"right-question rate = {_fmt_ci(n_correct_q, n_q_total)}    (главное число; правильный тип)")

# Сохраняем артефакт секции 3 — текст и опции первого вопроса по каждому кейсу.
_question_path = _save_section(
    "question",
    {
        "ts": RUN_TS,
        "git_commit": GIT_COMMIT,
        "api_model": settings.openai_model,
        "agent_model_flag": DEFAULT_AGENT_MODEL,
        "summary": {
            "ask_rate": ask_rate,
            "ask_rate_ci": ask_rate_ci,
            "right_question_rate": right_question_rate,
            "right_question_rate_ci": right_question_rate_ci,
            "n": n_q_total,
        },
        "rows": question_rows,
        "confusion_4x4": q_confusion.to_dict(),
    },
)
print(f"saved → {_question_path.name}")

# %% [markdown]
# ## Ограничения
#
# Что **НЕ измеряется** в этом прогоне и почему:
#
# - **Настоящие probabilities** (через `logprobs` или sampling). Используется
#   `agent_self_score` = словесная самооценка агента ("я думаю, X на 90%").
#   Это не калиброванная probability, а самоотчёт LLM. Известная патология
#   (round-number bias, не коррелирует с accuracy без ECE-калибровки).
#   На gpt-4o-mini теоретически можно получить настоящие probabilities через
#   `chat.completions.create(logprobs=True)`, но это выходит за scope MVP.
#   См. [`docs/adr/0004-drop-classifier-logprobs.md`](../../docs/adr/0004-drop-classifier-logprobs.md).
# - **ECE** (калибровка уверенности) — требует ≥25 кейсов на бин при M=5
#   бинах; на 25 кейсах раздел 2 → ~5/бин, шумно.
# - **AUTO rate / refusal recall** — для них нужны пороги
#   `AUTO_P_THRESHOLD` / `AUTO_MARGIN_THRESHOLD` в gate-функции; они ещё не
#   выбраны экспериментально. См. `docs/metrics/router-metrics.md`.
# - **Paraphrase consistency** — нужен набор парафразов (10 base × 3 вариации
#   = 30 кейсов); в текущий evalset не включено.
# - **Cross-run variance** — single run; cross-run std не считается. LLM-ответы
#   недетерминированны; повторный прогон даст слегка другие числа.
# - **Latency / cost per case** — не профилируем здесь; см. логи API.

# %% [markdown]
# ## Сводная таблица результатов

# %%
summary_table = pd.DataFrame([
    {
        "section": "Off-topic intake",
        "main_metric": "off-topic recall",
        "value": f"{intake_recall:.1%}",
        "95% CI": f"{intake_recall_ci[0]:.1%}-{intake_recall_ci[1]:.1%}",
        "N": TP + FN,
    },
    {
        "section": "Profile classification",
        "main_metric": "accuracy",
        "value": f"{accuracy:.1%}",
        "95% CI": f"{accuracy_ci[0]:.1%}-{accuracy_ci[1]:.1%}",
        "N": n_total,
    },
    {
        "section": "Question quality",
        "main_metric": "right-question rate",
        "value": f"{right_question_rate:.1%}",
        "95% CI": f"{right_question_rate_ci[0]:.1%}-{right_question_rate_ci[1]:.1%}",
        "N": n_q_total,
    },
])
summary_table

# %% [markdown]
# ## Воспроизводимость
#
# Чтобы повторить прогон:
#
# 1. Установить зависимости: `make install` (Poetry 2.4+, Python 3.12).
# 2. Задать `OPENAI_API_KEY` в окружении.
# 3. (Опционально) Изменить `VENTURESCOPE_OPENAI_MODEL` в `.env` — это
#    меняет реальную API-модель и в проде, и в этом ноутбуке одновременно.
# 4. Открыть этот ноутбук в Jupyter, прогнать ячейки сверху вниз.
# 5. Артефакты сохраняются в `notebooks/metrics/data/router_eval_*.json`.
#
# Для синхронизации `.py:percent ↔ .ipynb`:
# ```bash
# poetry run jupytext --sync notebooks/metrics/router_eval.py
# ```

# %% [markdown]
# ### Артефакты прогона
#
# JSON-файлы по каждой секции уже сохранены сразу после её метрик:
#
# - `data/router_eval_<ts>_intake.json` — рядки секции 1 + summary
# - `data/router_eval_<ts>_profile.json` — рядки секции 2 (с **полными
#   диалогами router'а** и ответами симулятора), confusion 5×5, per-class P/R/F1
# - `data/router_eval_<ts>_question.json` — рядки секции 3 (тексты и опции
#   первых вопросов router'а), confusion 4×4
#
# Файлы появляются по мере прогона — если упадёт секция 3, секции 1 и 2 уже
# зафиксированы.

# %%
print(f"Артефакты в {DATA_DIR}:")
for p in sorted(DATA_DIR.glob(f"router_eval_{RUN_FILE_TS}_*.json")):
    print(f"  {p.name}  ({p.stat().st_size // 1024} KB)")
