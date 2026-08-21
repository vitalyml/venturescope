# Lever Advisor (Pro) — дизайн V1

> Статус: бэкенд реализован (2026-05-29). UI, рендер карточек и крипто-оплата —
> отдельные ветки/модули (не в этом scope).
> Реализовано: `calculators/goal_seek.py`, пакет `lever_advisor/`, переиспользование
> `conversation/freeform_context.py` для grounding. Тесты минимальные (см. §8a).

## 1. Что это

Платная фича. Пользователь задаёт **цель** («выйти в плюс за 12 месяцев»),
система берёт уже посчитанный торнадо и находит **топ-3 рычага** и для каждого —
**до какого значения его крутить**, чтобы цель достигалась, с честной пометкой
правдоподобности.

Артефакт V1 должен **красиво презентоваться комиссии стартаперов** — это то, за
что платят. Поэтому V1 = простой + убедительный, а не максимально мощный движок.

Вывод (рендерит UI-модуль, не мы): короткий **вердикт** + **3 карточки**, на
карточке — рычаг, `сейчас X → надо Y`, бейдж правдоподобия, одна строка «почему».

## 2. Граница ответственности

В scope (этот модуль, бэкенд):

- Детерминированный `goal_seek` поверх калькулятора.
- LLM-оркестрация: маппинг свободной цели → `(метрика, направление, порог)`,
  выбор рычагов, вызов `goal_seek` как инструмента, нарратив.
- Pydantic-контракт результата + список пресетов-целей как константы.
- Шов (seam) проверки доступа `is_unlocked(...)` — заглушка под оплату.

**Вне scope** (другие ветки/модули):

- UI: Calculator-таб, кнопка оплаты, рендер карточек, dropdown пресетов.
- Крипто-оплата (другой разработчик, другая ветка).
- Поиск комбинаций рычагов (future).
- Дополнительные управленческие рычаги (`opex_marketing`, `founding_capital`) —
  future.

## 3. Зафиксированные решения (дерево grill-сессии)

| # | Развилка | Решение |
|---|----------|---------|
| 1 | Суть фичи | И ранжирование рычагов (из торнадо), **и** goal-seek (пороги) |
| 2 | Кто считает пороги | Детерминированный движок, **не** LLM-арифметика |
| 3 | Цель | Задаёт пользователь свободно; LLM мапит в `(метрика, направление, порог)` |
| 4 | Размерность | **Один рычаг за раз** (остальные на базе); комбинации — future |
| 5 | Архитектура | LLM ведёт процесс и **вызывает калькулятор как tool**; перебор порога — в коде |
| 6 | Гранулярность tool | `goal_seek(рычаг, цель)` — детерминированный, 1 вызов на рычаг; + опц. `run_what_if(overrides)` |
| 7 | Границы / недостижимость | **Широкий поиск + флаг правдоподобия** (`in_range` / `stretch ×N` / `unreachable`) |
| 8 | Множество рычагов | Набор торнадо (`_analysis_inputs`), ранжирован торнадо; LLM пробует топовые |
| 9 | Поверхность | Calculator-таб (кнопку рисует UI-модуль) |
| 10 | Рендер | 3 карточки + вердикт (форма контракта; рендер — UI-модуль) |
| 11 | Ввод цели | Пресеты + «своя цель» (UI; мы отдаём пресеты-константы) |
| 12 | Размещение кода | `calculators/goal_seek.py` + новый пакет `lever_advisor/` |
| 13 | Уровень абстракции шва | **L1-lite**: узкий функциональный шов (3 функции), без `Protocol`/реестра |
| 14 | Grounding-контекст для LLM | Переиспользуем **полный** `build_freeform_context` (а не самодельный мини-контекст) |

## 4. Дефолты по мелочам (согласованы)

- **Поддерживаемые метрики цели**: `break_even_month`, `runway_months`,
  `ending_cash`, `minimum_capital_required`, `ltv_to_cac_ratio`. Неподдержанная
  цель → статус `unsupported_goal` с понятным сообщением.
- **Модель LLM** — сильная (платная фича).
- **Бюджет**: LLM пробует ~топ-5 рычагов, в отчёт идут **3** достижимых/самых
  близких.
- **Никаких magic numbers** (правило CLAUDE.md): границы поиска — из
  `Parameter.valid_range` / доменных границ (`0..1` для churn/tax),
  правдоподобность — как отношение к uncertainty range, без зашитых
  «индустриальных» чисел.
- **Монотонность**: не полагаемся слепо — сначала грубая сетка для bracketing,
  потом бисекция; если знак не меняется → `unreachable`.

## 5. Существующая опора в коде

- Торнадо: `_build_tornado` →
  `list[SubscriptionRecurringTornadoRow]`
  (`src/venturescope/contracts/computed_subscription.py:94`). Строка содержит
  `input_path`, `metric_name` (одна из 4: `minimum_capital_required`,
  `ending_cash`, `runway_months`, `break_even_month`), `base/low/high`,
  `delta_abs`, `range_source`. Отсортирован по влиянию.
- Набор рычагов: `_analysis_inputs`
  (`src/venturescope/calculators/subscription_recurring.py:1283`) — цена,
  переменная себестоимость, churn, CAC, opex_salaries/rent/other, capex, tax.
  **Исключает** `founding_capital` и `opex_marketing` (управленческие решения) —
  для V1 этого набора достаточно.
- Перегон калькулятора: `calculate_subscription_recurring(document, *,
  projection_months, monte_carlo_runs, random_seed)` →
  `BusinessDocument` с `computed.subscription_recurring`.
- Переопределение входа: `_override_input(inputs, path, value)`
  (внутренний; для `goal_seek` нужен публичный путь перегона по dot-path).
- Инфра tool-loop: `llm.complete_with_tools` / `ToolTurnResult`
  (`src/venturescope/llm/tools.py`); эталон — `search/agent.py`.
- LLM structured output — Pydantic с `Field(description=...)` на каждом поле
  (правило CLAUDE.md).

## 6. Планируемая раскладка

```
calculators/goal_seek.py
  goal_seek(document, lever_path, metric, direction, target_value, *,
            projection_months) -> GoalSeekResult
    # grid-bracket → bisect, перегоняет calculate_subscription_recurring
    # GoalSeekResult: threshold | None, base_value, plausibility, reached

lever_advisor/
  public.py       analyze_levers(document, goal_text, *, projection_months,
                    llm=None, settings=None, grounding_context=None) -> LeverAnalysis
  agent.py        tool-loop: goal_seek + run_what_if; маппинг цели; нарратив;
                    числа отчёта берутся из записанных GoalSeekResult, не из текста LLM
  schema.py       LeverAnalysis(status, verdict, target, recommendations[], message),
                  LeverRecommendation(lever, current, target_value, delta_abs,
                                      plausibility, stretch_factor, reached, rationale),
                  GoalTarget(metric, direction, value, restated),
                  LeverAnalysisStatus = ok | unsupported_goal | no_reachable_lever | blocked
  prompts.py      build_system / build_user / format_lever_context (англ.)
  config.py       модель (strong), бюджет tool-calls, число рычагов
  entitlement.py  is_unlocked(...) — шов под крипто-оплату (заглушка)
  presets.py      список пресетов-целей как константы (для UI-модуля)

conversation/freeform_context.py   # поднято из notebooks/conversation/freeform_context.py
  build_freeform_context(document, idea, transcript, research_queries, value_rationale)
    -> Markdown grounding (idea, параметры+декомпозиция, KPI, торнадо, транскрипт, лог поиска)
  idea_from_document(document) -> dict   # минимальная idea для standalone-кейса
```

## 6a. Уровень абстракции и производительность

**Шов между `lever_advisor` и калькулятором — L1-lite (узкий функциональный
шов).** `calculators/goal_seek.py` отдаёт наружу ровно три конкретные функции, и
это весь обзор калькулятора для пакета `lever_advisor`:

```python
goal_seek(document, lever_path, metric, direction, target, *, projection_months) -> GoalSeekResult
list_levers(document) -> list[LeverSpec]       # path, label, current, bounds, uncertainty_range
evaluate(document, overrides) -> MetricValues  # дешёвый прогон = run_what_if
```

`lever_advisor` импортирует только эти функции и их dataclass'ы — **без
`Protocol`, без реестра калькуляторов**. Обоснование: goal_seek в любом случае
требует контракт (перегон-с-оверрайдом, список рычагов, метрика-по-имени);
оформить его узкими функциями — это фактический интерфейс, а не абстракция на
будущее. `Protocol` сейчас имел бы ровно один имплементор (premature
abstraction). Появится второй калькулятор → извлечь `Protocol` из этих трёх
функций дёшево, граница уже узкая.

**Дешёвый перегон — обязателен.** `calculate_subscription_recurring` за один
вызов считает rows + summary + торнадо + Monte Carlo. goal_seek перегоняет модель
десятки раз (бинарный поиск × несколько рычагов), поэтому **не имеет права**
вызывать полный калькулятор на каждой итерации. Внутри `goal_seek`/`evaluate`
используем дешёвый путь: `_collect_inputs → _override_input → _build_monthly_rows
→ _build_summary → метрика` (без `_build_tornado` и `_build_monte_carlo`). Именно
поэтому goal_seek живёт **внутри** `calculators/` — ему нужны приватные хелперы
калькулятора; наружу (в `lever_advisor`) приватности не утекают.

## 6b. Grounding-контекст (переиспользование `build_freeform_context`)

LLM-агенту нужен бизнес-контекст, чтобы понять идею, осмыслить декомпозицию чисел
и написать вменяемые rationale/verdict. Вместо самодельного мини-контекста
переиспользуем **полный сборщик** `conversation.freeform_context.
build_freeform_context` — тот же grounding, что и у платного free-form Q&A: идея +
профиль, параметры с **рекурсивной декомпозицией** (Level-1 → Level-2), KPI,
ранжирование чувствительности (торнадо), транскрипт, лог веб-поиска.

- Сборщик **поднят из ноутбука** (`notebooks/conversation/freeform_context.py`,
  «Next steps #1») в `src/venturescope/conversation/freeform_context.py` —
  чистые функции, без I/O. Один источник истины для обеих фич.
- `analyze_levers(..., grounding_context=None)`: вызывающая сторона (поверхность
  с доступом к разговору) собирает полный контекст из SQL/чекпойнтера и передаёт
  его. Если не передан (standalone Calculator-таб без разговора) — строим
  **документ-only** контекст тем же сборщиком через `idea_from_document(document)`
  (idea минимальна, transcript/research пустые; параметры+декомпозиция+KPI рендерятся
  из документа).
- Импакт-ранжирование рычагов теперь живёт **внутри** grounding-блока (секция
  «Inputs the result is most sensitive to»), поэтому отдельный `format_tornado`
  убран; в промпт идёт только список `lever_path` для tool-enum'ов.

Зависимость: `lever_advisor` → `conversation.freeform_context` →
`ui.calculator` (проекция `params/provenance/formulas_from_document`). Импорт
`ui.calculator` тянет `streamlit`/`pandas`, но без сайд-эффектов (сервер не
поднимается). Чистый рефактор проекции из `ui/` в нейтральный модуль — на будущее.

## 7. Поток

1. UI (не мы) проверяет `is_unlocked()` после оплаты и вызывает
   `analyze_levers(document, goal_text)`.
2. LLM мапит `goal_text` → `GoalTarget(metric, direction, value)`; если метрика
   вне поддержанных → `LeverAnalysisStatus.unsupported_goal`.
3. LLM получает готовый торнадо (ранжирование) как контекст, выбирает ~топ-5
   рычагов, на каждый делает один вызов `goal_seek`.
4. `goal_seek` детерминированно (grid-bracket → bisect) ищет пороговое значение
   рычага, возвращает `threshold` + `plausibility`.
5. LLM собирает топ-3 (достижимых/ближайших), пишет вердикт + по одной строке на
   рычаг.
6. Возвращается `LeverAnalysis`; рендер карточек — UI-модуль.

## 8. Контракт правдоподобия

- `in_range` — порог в пределах uncertainty range рычага (реалистично).
- `stretch` — достижимо, но за пределами реалистичного диапазона; несём кратность
  (`×N от реалистичного`) как сигнал «одним рычагом тяжело».
- `unreachable` — цель не достигается ни при каком значении в границах поиска
  (или метрика немонотонна и знак не меняется).

Если **все** рычаги `unreachable` — вердикт честно говорит «одним рычагом цель
недостижима, нужна комбинация / пересмотр модели».

## 8a. Тестирование

**В рамках этой задачи покрытие тестами минимальное** (экономим время): один-два
smoke-теста на `goal_seek` (достижимо `in_range`, недостижимо `unreachable`) и
sanity-проверка, что `evaluate` совпадает с полным калькулятором на базе.
Полноценный набор кейсов (`stretch`-фактор, немонотонность, детерминизм,
FakeLLM-сценарии) — отдельной задачей.

## 9. Открытые вопросы / отложено

- Комбинации рычагов (frontier) — future.
- Управленческие рычаги `opex_marketing` (и, при необходимости,
  `founding_capital`) — future; связь marketing→acquisition в модели надо
  проверять отдельно.
- Кэширование результата при неизменных входах — не для V1.
- Реальная крипто-оплата — другая ветка; у нас только `is_unlocked()` seam.
