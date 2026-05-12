# Метрики планнера

Offline-оценка `planner/` на golden-сьюте. Прод-наблюдаемость вне скоупа MVP.

5 метрик, всё считается из реального state планнера: `state.status`, `state.last_calculation_status`, финальная `state.schema`, `state.attempts`. Без выдуманных сигналов.

---

## M1. Task success rate

**Что**: доля кейсов, где планнер дошёл до конца с рабочим документом.

**Формула**:

```text
M1 = count(state.status == "done" AND state.last_calculation_status == "OK") / total_cases
```

**Цель**: ≥ 0.85.

**Реализация**: после `run_planner_step` читаем финальный state (через checkpointer по `planner_thread_id(conversation_id)`), считаем булеву и агрегируем.

---

## M2. Recall (coverage)

**Что**: какую долю критичных полей планнер заполнил **правильно** из всех, для которых есть эталон.

**Классификация (на каждое (кейс, критичное поле))**:

- **TP** — планнер заполнил, значение совпало
- **FP** — планнер заполнил, значение НЕ совпало
- **FN** — планнер не заполнил (golden задан)

**Формула**:

```text
match(predicted, golden):
  - категориальные: exact match
  - численные: predicted ∈ ±10% golden  OR  predicted ∈ golden.valid_range

Recall = TP / (TP + FN)
```

Macro-mean по полям из `profile.critical_parameters`.

**Цель**: ≥ 0.7.

**Реализация**: вытащить `Parameter.value` по dot-path из `state.schema`, сравнить с `case.golden[field]`. Толерантности — в одном модуле `metrics/match.py`, чтобы шкала была единой.

---

## M3. Precision (gate)

**Что**: когда планнер заполняет поле — насколько часто значение правильное. Игнорирует пропуски.

**Формула**:

```text
Precision = TP / (TP + FP)
```

Категории TP / FP / FN — те же что в M2.

**Цель**: ≥ 0.95. Жёсткий gate — ниже = блокер.

**Зачем отдельно от M2 (Recall)**: галлюцинация (FP) дороже пропуска (FN). Юзер увидит мусор в калькуляторе. Recall и Precision вместе разделяют:

- высокий Recall + высокий Precision → хорошо везде ✓
- низкий Recall + высокий Precision → «осторожный, мало знает» (приемлемо)
- любой Recall + низкий Precision → «врёт уверенно» ✗ (блокер)

**Реализация**: те же толерантности что в M2, агрегат другой — пропуски не входят в знаменатель.

---

## M4. User questions per case

**Что**: среднее число вопросов юзеру за кейс.

**Формула**:

```text
M4 = mean(count(a for a in state.attempts if a.action == "ask_user")) per case
```

**Цель**: монотонное снижение от релиза к релизу **при стабильных Recall/Precision**. Сама по себе не таргет — диагностика баланса:

| M4 | Recall | Precision | Диагноз |
|---|---|---|---|
| ↓ | ↑ | стабильный | планнер учится извлекать сам ✓ |
| ↓ | ↑ | ↓ | стал смелее, но врёт ✗ |
| ↓ | ↓ | ↓ | сдался + выдумывает ✗ |
| ↑ | ↓ | стабильный | трусит, спрашивает вместо извлечения |

**Реализация**: фильтр по `attempts` (плоский dict `field → list[Attempt]` в `state.attempts`).

---

## M5. Question quality (LLM-as-judge)

**Что**: качество текста вопросов, которые планнер задаёт юзеру.

**Когда применять**: только на `attempts` с `action == "ask_user"`.

**Промпт судьи** (один критерий, JSON-вывод, temperature=0):

```text
Контекст: планнер собирает бизнес-документ. Сейчас он спросил пользователя.

Дано:
- target_field: {a.target_field}
- описание поля: {field_doc}
- текущая схема (заполненные поля): {filled_fields_summary}
- текст вопроса: "{a.query_or_question}"

Оцени по одному критерию: вопрос ясный, конкретный, спрашивает ровно
про target_field, не дублирует уже известное, не содержит жаргона,
не задаёт несколько вопросов в одном.

Сначала reasoning (2-3 предложения), потом score:
- 3 = можно отдать пользователю как есть
- 2 = понятный, но один заметный изъян
- 1 = непонятный / лишний / двойной / выдуманный

Если данных не хватает — score = "insufficient_information".

Output JSON: {"reasoning": "...", "score": 1|2|3|"insufficient_information"}
```

**Калибровка**: 30–50 ручных меток. Целевой Cohen's κ ≥ 0.6 vs. человек. Перепроверка после смены модели или промпта.

**Цель**: mean ≥ 2.5; доля `1` ≤ 10%.

**Реализация**: пройти по всем `ask_user` attempts по сьюту, собрать judge-вызовы в один батч, агрегировать.

---

## Реализация сьюта

### Структура кейса (YAML)

```yaml
# tests/eval/cases/plant_care_subscription.yaml
id: plant_care_subscription
idea:
  description: "Подписка на напоминания об уходе за растениями"
  location: "RU"
  currency: "USD"
  today: "2026-05-10"
profile: subscription_recurring
golden:
  revenue_streams[0].price_per_unit: 9
  revenue_streams[0].pricing_model: subscription
  capex_initial: 5000
  opex_marketing_monthly: 1000
  # ... остальные critical_parameters
scripted_answers:        # для ask_user-перехватов
  capex_initial: "около 5 тысяч долларов на разработку и оформление"
  opex_marketing_monthly: "1000 долларов в месяц"
```

### Раннер

`tests/eval/runner.py`:

1. Загрузить кейсы.
2. Для каждого: создать `BusinessIdea`, поднять planner subgraph с `MemorySaver`, вызвать `run_planner_step`.
3. На каждый `interrupt` (ask_user) — отдать ответ из `scripted_answers[target_field]` через `Command(resume=...)`.
4. После `state.status == "done"` или `"aborted"` — собрать финальный state.
5. Вычислить M1–M4 детерминированно. M5 запустить отдельным проходом по собранным `ask_user` attempts.
6. Сохранить отчёт `eval_report.json` (метрики + per-case разбивка).

### Детерминизм

- LLM: `temperature=0`, фиксированная модель в `PlannerSettings`.
- Search: первая итерация — реальный поиск, дальше **снапшот в `tests/eval/fixtures/`** и подстановка через `FakeSearch`. Иначе M1–M3 будут плыть от дня ко дню.
- Дата: `idea.today` фиксирована per кейс.

---

## Регрессионная петля

Найденный фейл (на демо, ручном прогоне, ревью) → новый YAML-кейс с `golden` и `scripted_answers` → сьют падает → чиним планнер до зелёного. Кейс остаётся навсегда.

---

## Что осознанно НЕ берём

| | Почему |
|---|---|
| Iterations / efficiency metrics | Шумно. Если планнер крутится впустую — увидим через падение M1 или рост M4 |
| Policy compliance ассерты | Полезный debug-сигнал в логах, но не top-line метрика. Нарушения тащат за собой M1/M3 |
| Per-node groundedness (observe vs observe_user) | Прячется внутри M3. Разделить — только если в кейсах увидим перекос источников галлюцинаций |
| Trajectory eval (последовательность действий) | Дорого размечать, многие пути валидны |
| Прод-observability | Вне скоупа MVP |
