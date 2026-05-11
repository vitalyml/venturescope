# Router

`venturescope.router` выбирает бизнес-профиль для идеи пользователя.

Главная задача роутера - понять, к какому concrete profile из
`src/venturescope/schema/profiles` относится идея. Если по первому описанию это
непонятно, роутер задает один или несколько уточняющих вопросов.

## Общая идея

Роутер использует одну LLM-роль — **Agent**. Agent ведет диалог и решает, что
делать дальше: оценить идею через свой `classify`-tool, спросить пользователя
или завершить работу. Внутри `classify` agent сам возвращает `profile_scores`
по списку профилей; `dialog.py` нормализует их в percent-distribution через
helpers в `classifier.py`.

Финальные `selected_profiles` и `agent_confidence` строит controller
детерминированно из `session.last_distribution`; список `profiles`, переданный
в `submit_final_answer`, игнорируется. Отдельного logprobs-классификатора нет —
см. `docs/adr/0004-drop-classifier-logprobs.md`.

## Как проходит один диалог

1. `start_router_dialog()` загружает профили из JSON, назначает им короткие
   labels `A`, `B`, `C` и создает `RouterSession`.
2. `continue_router_dialog()` вызывает agent model.
3. Agent вызывает один из рабочих инструментов:
   `classify`, `ask_user`, `submit_final_answer` или
   `submit_unresolved_answer`.
4. Если вызван `classify`, agent в аргументах присылает `profile_scores`;
   `dialog.py` нормализует их через `probs_to_percent_distribution` и сохраняет
   результат в `session.last_distribution`.
5. Если вызван `ask_user`, роутер возвращает `RouterStep` со статусом
   `question`. Вопрос содержит короткое поле `reason`, зачем он нужен.
6. Когда пользователь отвечает, этот ответ записывается в историю как tool
   response, и `continue_router_dialog()` продолжает цикл.
7. Когда agent вызывает `submit_final_answer` или `submit_unresolved_answer`,
   роутер возвращает `RouterResult`.

Упрощенно:

```text
user idea
  -> RouterSession
  -> agent decides next action
  -> agent scores via classify tool OR router asks user
  -> agent decides again
  -> RouterResult
```

## Состояние

Вся память диалога лежит в `RouterSession`.

Самые важные поля:

- `messages` - история для Chat Completions, включая system prompt, tool calls и
  tool responses.
- `dialogue` - человекочитаемая история для UI: что написал пользователь и что
  спросил роутер.
- `last_distribution` - последний percent-distribution по профилям, нормализованный из `profile_scores` agent'а.
- `needs_classification` - флаг, что перед финальным ответом нужен свежий
  `classify` с текущим контекстом.
- `pending_question` - вопрос, на который сейчас нужен ответ пользователя.
- `pending_tool_call_id` - id tool call, к которому нужно привязать ответ
  пользователя.

Важно: после каждого вызова берите новую `session` из `RouterStep`. В ней лежит
обновленное состояние.

## Публичный API

Обычный ручной цикл:

```python
from venturescope.router import continue_router_dialog, start_router_dialog

session = start_router_dialog("B2B SaaS для аналитики маркетинга")
step = continue_router_dialog(session)

if step.question:
    step = continue_router_dialog(step.session, "Команды маркетинга платят подписку")

if step.result:
    print(step.result.selected_profiles)
```

Автоматический цикл, если ответы можно получить из функции:

```python
from venturescope.router import run_router_dialog

result = run_router_dialog(
    "Маркетплейс услуг для ремонта",
    answer_provider=lambda question: "Клиенты платят комиссию с заказа",
)
```

Ручная проверка через Streamlit:

```bash
poetry run venturescope-router
```

Оценка на фиксированном calibration dataset:

```bash
poetry run venturescope-router-eval
```

Или из notebook:

```python
from venturescope.router import format_evaluation_summary, run_and_save_evaluation

rows, summary, path = run_and_save_evaluation()
print(path)
print(format_evaluation_summary(summary))
```

## Что возвращает роутер

`continue_router_dialog()` возвращает `RouterStep`.

Возможные варианты:

- `status = question` - нужно показать пользователю `step.question`.
- `status = complete` - работа завершена, результат лежит в `step.result`.
- `status = error` - произошла ошибка, детали лежат в `step.error` и
  `step.result.error`.

Финальный `RouterResult` содержит:

- `selected_profiles` - выбранные concrete profiles, максимум два.
- `all_profile_probabilities` - последняя вероятность по всем профилям.
- `agent_confidence` - confidence, вычисленный controller из последнего
  classifier distribution.
- `dialogue` - история вопросов и ответов.
- `reasoning` - короткое объяснение финального выбора.
- `resolution` - `resolved` для concrete profile или unresolved причина.
- `missing_fields` - недостающие поля для unresolved результата.

Обычный resolved result возвращается через `submit_final_answer` и содержит
один или два concrete profile. Agent передает только `reasoning`; source of
truth для `selected_profiles` и `agent_confidence` - `session.last_distribution`.

```python
RouterResult(
    selected_profiles=[ProfileMatch(profile_name="subscription_recurring", probability=86)],
    all_profile_probabilities={"subscription_recurring": 86, "project_contract": 14},
    agent_confidence=82,
    reasoning="Customers pay a recurring subscription.",
    resolution="resolved",
    missing_fields=[],
)
```

Unresolved result возвращается через `submit_unresolved_answer`, если concrete
profile выбирать нельзя: монетизация не определена, информации недостаточно,
механика вне текущей таксономии или пользователь решил остановиться.

```python
RouterResult(
    selected_profiles=[],
    all_profile_probabilities={"subscription_recurring": 35, "project_contract": 33},
    agent_confidence=None,
    reasoning="The user has not defined how the product will make money yet.",
    resolution="monetization_not_defined",
    missing_fields=["monetization"],
)
```

## UI and integration handling

`RouterStepStatus.COMPLETE` означает, что router завершил работу, но не всегда
означает concrete profile. Потребители должны проверять `result.resolution`.

- Если `result.resolution == "resolved"`, используйте `selected_profiles` как
  раньше.
- Если `result.resolution != "resolved"`, показывайте отдельное unresolved
  состояние, `missing_fields` и `reasoning`.
- Нельзя интерпретировать пустой `selected_profiles` как ошибку без проверки
  `resolution`.
- Для unresolved результата `selected_profiles` остается пустым; не
  подставляйте `generic` и не запускайте forced classification.

Пример unresolved payload для внешнего UI:

```json
{
  "resolution": "monetization_not_defined",
  "selected_profiles": [],
  "missing_fields": ["monetization"],
  "reasoning": "Product is described, but monetization is not defined."
}
```

## Объяснения действий

Отдельного protocol tool для объяснений нет. Короткие объяснения лежат прямо в
рабочих действиях:

- `ask_user.reason` - почему сейчас нужен этот вопрос.
- `submit_final_answer.reasoning` - короткое объяснение agent; сами финальные
  профили выбирает controller.
- `submit_unresolved_answer.reasoning` - почему диалог завершен без concrete
  profile.

## Как выбираются профили

Профили лежат в `src/venturescope/schema/profiles`.

`profiles.py`:

- читает все JSON-файлы профилей;
- пропускает `generic`, потому что финальный ответ должен быть конкретным;
- назначает профилям labels `A`, `B`, `C` для classifier.

Agent через `classify` tool возвращает `profile_scores` (по одному score на
каждый профиль). `dialog.py` нормализует scores в percent-distribution через
`probs_to_percent_distribution` — сумма равна 100, без сглаживания. Порог
high-confidence — прямая константа `HIGH_CONFIDENCE_THRESHOLD_PCT = 80`
из `router.config`.

Перед вызовом `classify` работает prompt-based evidence gate. Router разрешает
скорить concrete profiles только после явного evidence о том, как бизнес
зарабатывает деньги. Если монетизация отсутствует, неизвестна или пользователь
говорит, что дохода нет, router должен задать monetization question или
завершиться unresolved через `submit_unresolved_answer`. Тип продукта сам по
себе не должен использоваться для вывода revenue model: bot, SaaS, AI tool или
app не означают subscription без явного payment mechanics.

Если distribution уверен достаточно сильно, agent обычно завершает диалог, но
финальный выбор профилей делает controller из `session.last_distribution`. Если
распределение размыто или идея слишком общая, agent задает уточняющий вопрос.

## Файлы модуля

- `dialog.py` - главный контроллер цикла. Здесь исполняются tool calls и
  меняется состояние сессии.
- `agent.py` - один вызов agent model и нормализация tool calls.
- `classifier.py` - helpers для нормализации `profile_scores` от agent в
  percent-distribution и подсчёта high-confidence threshold.
- `profiles.py` - загрузка JSON-профилей и подготовка контекста для prompt.
- `prompts.py` - system prompt для agent.
- `tools.py` - JSON-схемы инструментов agent.
- `evaluator.py` - scripted calibration dataset, запуск реального dialog API и
  сводные метрики качества.
- `models.py` - Pydantic-модели публичного контракта.
- `config.py` - модели, лимиты и числовые настройки.
- `app.py` - Streamlit UI для ручной проверки.

## Лимиты и fallback

- `DEFAULT_MAX_QUESTIONS` ограничивает число вопросов пользователю.
- `DEFAULT_MAX_ITERATIONS` ограничивает внутренний цикл agent/tool calls.
- Если agent не смог нормально завершить сценарий, роутер пытается собрать
  fallback-результат из `last_distribution`.
- После ответа пользователя router не принимает `submit_final_answer` до нового
  вызова `classify`, чтобы не использовать старое распределение вероятностей.
- Для реальных вызовов нужен OpenAI-клиент. В тестах можно передать fake
  `client` в `continue_router_dialog()` или `run_router_dialog()`.
