# Спецификация калькулятора регулярной подписки

## Обзор

Этот документ описывает первую production-реализацию финансового калькулятора `subscription_recurring` для VentureScope.

Калькулятор преобразует заполненный `BusinessDocument` в детерминированные расчётные выходные данные для бизнеса с подпиской или иной регулярной выручкой. Он также выполняет ограниченный анализ неопределённости на основе метаданных `Parameter`, которые уже присутствуют в документе.

Дизайн основан на прототипе в:

- `notebooks/calculator/subscription_recurring_app.py`
- `notebooks/calculator/compass_artifact_wf-86750e8e-18bd-4fb5-a0cc-7b15468be03f_text_markdown.md`

Production-калькулятор должен быть чистой доменной логикой. Он не должен зависеть от Streamlit, Pandas, Altair, SQLAlchemy, LangGraph, LLM-клиентов или runtime-сервисов приложения.

## Цели

- Рассчитывать детерминированную базовую модель подписки на основе явно заданных входных параметров.
- Отказываться от расчёта, если обязательные входные данные отсутствуют, невалидны, являются значениями по умолчанию или недостаточно квалифицированы слоем planner/acquisition.
- Сохранять семантику происхождения данных и уверенности, записывая скалярные рассчитанные выходные значения как claims типа `Parameter[...]`.
- Сохранять ограниченный рассчитанный результат в `BusinessDocument.computed`, включая месячные детерминированные строки, сводные метрики, результаты tornado-анализа и сводные результаты Monte Carlo.
- Делать Monte Carlo воспроизводимым за счёт обязательного явного random seed.
- Использовать `Parameter.valid_range` и `Parameter.confidence` для вывода диапазонов неопределённости.
- Возвращать достаточно расчётных данных, чтобы последующий critic-модуль мог оценить качество модели, подозрительные результаты и следующие потребности в уточнении.

## Не-цели для V1

- Реализация planner/acquisition.
- Реализация critic.
- Конвертация валют.
- Годовой биллинг, предоплаты, скидки и отложенная выручка.
- Планы найма или помесячные графики OPEX.
- Насыщение CAC или кривые эффективности маркетинга.
- Сценарии ценовой эластичности.
- Несколько потоков выручки.
- Profile calculators, кроме `subscription_recurring`.
- Сохранение сырых выборок Monte Carlo.

## Архитектура

Реализация должна использовать три слоя:

```text
BusinessDocument
  -> subscription calculator
  -> ComputedMetrics.subscription_recurring
```

Рекомендуемая структура пакета:

```text
src/venturescope/calculators/
├── __init__.py
├── subscription_recurring.py
└── uncertainty.py
```

Модели контрактов должны оставаться в:

```text
src/venturescope/contracts/
```

Если `computed.py` станет слишком большим, модели рассчитанных данных, специфичные для подписки, можно перенести в соседний файл, например:

```text
src/venturescope/contracts/computed_subscription.py
```

Направление зависимостей:

```text
calculators -> contracts
contracts -/-> calculators
```

Модуль калькулятора может использовать стандартную библиотеку и контрактные модели Pydantic. Он не должен использовать Pandas. UI и notebooks могут конвертировать типизированные строки в DataFrames после выполнения расчёта.

## Граница BusinessDocument

`BusinessDocument` хранит бизнес-факты, допущения, выбор профиля и рассчитанные выходные данные. Он не должен хранить runtime-состояние диалога.

Subscription calculator записывает рассчитанные выходные данные в:

```text
BusinessDocument.computed.subscription_recurring
```

Результат critic не должен храниться под `computed`. Вердикты, проблемы и уточняющие вопросы critic относятся к состоянию conversation/workflow или к отдельному artifact, потому что они описывают процесс проверки, а не рассчитанные бизнес-факты.

## Обязательные изменения контрактов

### ParameterStatus

Добавить явные статусы для edge cases рассчитанных выходных данных:

```python
class ParameterStatus(str, Enum):
    """Жизненный цикл claim типа Parameter.

    MISSING: нет пригодного значения.
    FOUND: значение было собрано из нерасчётного источника.
    FOUND_LOW_CONFIDENCE: значение было собрано, но его нужно уточнить.
    FALLBACK_DEFAULT: значение взято из default и должно быть видно пользователю.
    USER_ASKED: система запросила это значение у пользователя.
    CALCULATED: значение получено детерминированным расчётом.
    UNAVAILABLE: значение обычно релевантно, но не может быть рассчитано.
    NOT_APPLICABLE: значение неприменимо к этому бизнесу/профилю/ситуации.
    """
```

Примеры `UNAVAILABLE`:

- LTV нельзя рассчитать, потому что churn равен нулю.
- LTV:CAC нельзя рассчитать, потому что CAC не предоставлен.

Примеры `NOT_APPLICABLE`:

- CAC payback неприменим, когда нет платного привлечения.

### Форма ComputedMetrics

Сохранить существующие flat fields для совместимости:

```text
computed.monthly_revenue_projection
computed.monthly_costs_projection
computed.monthly_net_cash_projection
computed.break_even_month
computed.runway_months
computed.ltv
computed.ltv_to_cac_ratio
computed.payback_period_months
```

Добавить типизированную секцию, специфичную для профиля:

```text
computed.subscription_recurring
```

Эта секция, специфичная для профиля, должна содержать полный ограниченный рассчитанный результат для subscription calculator.

Скалярные сводные метрики внутри секции, специфичной для профиля, должны быть значениями `Parameter[...]` со следующими свойствами:

```text
source = CALCULATED
status = CALCULATED / UNAVAILABLE / NOT_APPLICABLE
confidence = inherited from relevant high-impact inputs
unit/currency = explicit
notes = explanation for unavailable or edge-case results
```

Месячные строки и компактные строки анализа могут использовать обычные типизированные числа, потому что это структурированные расчётные строки, а не самостоятельные claims.

## Запрос к калькулятору

Калькулятор не должен использовать скрытые значения по умолчанию для расчётных параметров.

Он должен принимать явные runtime settings:

```python
calculate_subscription_recurring(
    document: BusinessDocument,
    *,
    projection_months: int,
    monte_carlo_runs: int,
    random_seed: int,
) -> BusinessDocument
```

Точный return type может быть одним из двух вариантов:

- новый `BusinessDocument` с заполненным `computed.subscription_recurring`; или
- типизированный объект результата, который можно применить к документу через слой schema patch/updater.

Реализация должна соответствовать архитектуре patch/update проекта. Модули не должны напрямую мутировать shared documents после того, как patching будет полностью внедрён.

Runtime settings:

- `projection_months` — длина детерминированной таблицы прогноза.
- `monte_carlo_runs` — запрошенное количество simulations.
- `random_seed` делает Monte Carlo воспроизводимым.

Validation:

- `1 <= projection_months <= 60`
- `monte_carlo_runs` должен быть задан явно.
- `random_seed` должен быть задан явно.

Рекомендуемая orchestration policy вне калькулятора:

- интерактивные/UI-расчёты могут запрашивать около 2 000 Monte Carlo runs;
- отчётные/финальные расчёты могут запрашивать около 10 000 runs;
- tests могут запрашивать 200-500 runs;
- UI/orchestrator может предложить меньшее количество runs, если расчёт идёт слишком медленно.

Калькулятор измеряет прошедшее время, но не должен незаметно менять запрошенное количество runs.

## Контракт входных данных

Калькулятор в V1 поддерживает только один основной subscription stream:

```text
revenue_streams[0]
```

Если присутствуют дополнительные `revenue_streams`, V1 не должен объединять их в модель подписки. Он должен рассчитывать только `revenue_streams[0]` и добавлять warning о том, что дополнительные потоки выручки не включены.

### Обязательные входные данные

Эти входные данные обязательны для базового расчёта:

```text
revenue_streams[0].price_per_unit
revenue_streams[0].units_per_month_initial
revenue_streams[0].variable_cost_per_unit
revenue_streams[0].growth_rate_monthly
customer_dynamics.monthly_churn_rate
  or customer_dynamics.monthly_retention_rate
core.opex_salaries_monthly
core.opex_rent_utilities_monthly
core.opex_software_tools_monthly
core.opex_marketing_monthly
core.opex_other_monthly
core.founding_capital
core.capex_initial
```

`core.capex_initial` должен быть явно заполнен, даже если значение равно нулю:

```text
value = 0
source = USER or DOCUMENT
notes = "User confirmed no initial capex."
```

Калькулятор не должен трактовать отсутствующий capex как ноль.

Все нулевые значения, которые влияют на результат, должны быть явными claims от пользователя/документа/интеграции, а не отсутствующими значениями, интерпретированными как ноль.

### Условные входные данные

`customer_dynamics.acquisition_cost_per_customer` обязателен, когда:

- `core.opex_marketing_monthly.value > 0`, потому что платное привлечение моделируется как маркетинговый бюджет, делённый на CAC; или
- ожидается расчёт LTV:CAC и CAC payback.

Если CAC отсутствует и маркетинговый бюджет равен нулю, базовая симуляция подписки всё ещё может выполняться, но метрики, связанные с CAC, должны иметь статус `NOT_APPLICABLE` или `UNAVAILABLE` с примечаниями.

`core.effective_tax_rate` является optional:

- если он предоставлен, модель рассчитывает денежный поток после налогов;
- если он отсутствует, модель рассчитывает денежный поток до налогов и записывает warning.

Калькулятор не должен вставлять tax-rate default.

`core.target_runway_months` является optional:

- если он предоставлен, Monte Carlo рассчитывает `probability_cashout_before_target`;
- если отсутствует, этот target-risk metric не рассчитывается.

Калькулятор всё равно может рассчитывать `probability_cashout_within_projection`.

Если `target_runway_months > projection_months`, целевой риск нельзя честно рассчитать. Запрос должен завершиться ошибкой валидации или дать blocking error.

## Предположения о качестве planner

Слой planner/acquisition отвечает за сбор объяснимых входных данных. Он не должен передавать числа «с потолка» так, будто это надёжные факты.

Калькулятор не является заменой planner, но должен защитно блокировать входные данные, которые нарушают quality contract.

Обязательные/high-impact inputs должны иметь:

- explicit `value`;
- non-default `status`;
- non-null `confidence`;
- source metadata;
- currency для денежных inputs;
- components/provenance, когда это требуется политикой.

Если обязательный/high-impact input использует `ParameterStatus.FALLBACK_DEFAULT`, калькулятор должен блокировать расчёт. Defaults, которые существенно влияют на результат, неприемлемы как inputs для V1.

Низкая confidence разрешена, если confidence присутствует. Низкая confidence должна снижать уверенность выходных данных и расширять диапазоны неопределённости; сама по себе она не должна блокировать базовый расчёт.

## Политика компонентов для агрегатов

Planner должен собирать components для агрегированных значений. Calculator должен защитно блокировать необъяснённые high-impact aggregates.

Для `subscription_recurring` V1 эти paths требуют объяснения, когда значение больше нуля:

```text
core.opex_salaries_monthly
core.opex_marketing_monthly
core.opex_other_monthly
core.capex_initial
```

Предпочтительный будущий механизм — profile field policy, например:

```text
field_policy[path].requires_components = true
```

V1 может жёстко задать указанные subscription paths, пока profile policies не поддерживают это напрямую.

Правило:

```text
if requires_components
and value > 0
and components are empty
and source is USER or DEFAULT
then block calculation with unexplained_aggregate
```

Надёжные источники, такие как `DOCUMENT`, `WEB` или будущие integration sources, могут приниматься без components, но всё равно должны включать `source_ref`, когда возможно.

Если `source_ref` отсутствует для надёжного источника, расчёт может продолжиться с warning.

`Parameter.value` остаётся агрегированным значением, которое потребляет calculator. Components объясняют/поддерживают этот агрегат; они не заменяют `value`.

## Политика валют

V1 не выполняет FX conversion.

Все денежные inputs должны иметь currency, и все денежные inputs должны использовать одну и ту же currency.

Если у любого обязательного/high-impact денежного input отсутствует currency, расчёт блокируется.

Если присутствуют несколько валют, расчёт блокируется с mixed-currency error.

Все рассчитанные денежные outputs используют единую входную currency.

TODO:

```text
Добавить FX conversion для mixed-currency inputs через внешний rates API.
Сохранять fx_rate_date и fx_rate_refs в CalculationContext, когда используется conversion.
```

## Интерпретация входных данных

### Growth

`revenue_streams[0].growth_rate_monthly` интерпретируется как валовое органическое привлечение подписчиков до churn.

Formula:

```text
new_organic = subscribers_start * growth_rate_monthly
```

Это не чистый рост после churn.

Если пользователь говорит «мы растём на 5% в месяц», planner должен уточнить, означает ли это чистый рост после churn или валовый органический рост до churn.

Validation:

```text
growth_rate_monthly >= 0
```

Отрицательное валовое органическое привлечение в этой модели невалидно. Снижение клиентской базы должно быть представлено через churn/retention или через будущий явный драйвер потерь.

### Churn и retention

Calculator принимает churn напрямую или выводит его из retention:

```text
if monthly_churn_rate is present:
    churn = monthly_churn_rate
elif monthly_retention_rate is present:
    churn = 1 - monthly_retention_rate
else:
    missing input
```

Если одновременно присутствуют churn и retention, они должны быть согласованы:

```text
monthly_churn_rate == 1 - monthly_retention_rate
```

Небольшой floating-point tolerance допустим. Существенный конфликт блокирует расчёт.

### Marketing и CAC

`core.opex_marketing_monthly` интерпретируется в V1 как бюджет платного привлечения. Это одновременно:

- cash expense; и
- драйвер новых платно привлечённых подписчиков через CAC.

Formula:

```text
new_paid = opex_marketing_monthly / acquisition_cost_per_customer
```

Это уместно только тогда, когда маркетинговая сумма является performance/growth acquisition spend с прямой CAC-интерпретацией.

Planner должен отделять бренд/PR/конференции/контентные накладные расходы в other OPEX, а не передавать их как маркетинг платного привлечения.

Если `opex_marketing_monthly > 0`, CAC обязателен.

Если `CAC = 0` и `opex_marketing_monthly > 0`, расчёт невалиден.

Если `CAC = 0` и `opex_marketing_monthly = 0`, paid acquisition равен нулю, а CAC-related ratios неприменимы.

### Cash Timing

V1 считает, что признанная subscription revenue поступает как cash в том же месяце.

TODO:

```text
Это упрощение. V1 считает, что recognized subscription revenue собирается как cash
в том же месяце. Annual prepayments, annual discounts и deferred revenue
должны моделироваться отдельно.
```

### Taxes

Если `effective_tax_rate` предоставлен, tax применяется только когда monthly operating profit положителен:

```text
tax = max(0, operating_profit) * effective_tax_rate
```

Если `effective_tax_rate` отсутствует, калькулятор использует денежный поток до налогов и записывает warning.

TODO:

```text
V1 не моделирует tax loss carryforwards или jurisdiction-specific tax rules.
```

### Salaries и OPEX timing

V1 использует фиксированные monthly OPEX components на всём горизонте прогноза:

```text
monthly_opex = salaries + rent_utilities + software_tools + marketing + other
```

TODO:

```text
Добавить hiring plans и monthly OPEX schedules в более поздней версии.
```

## Жёсткая валидация

Расчёт должен блокироваться в следующих случаях:

- отсутствуют обязательные входные данные;
- у обязательных/high-impact inputs отсутствует confidence;
- обязательные/high-impact inputs имеют `FALLBACK_DEFAULT`;
- у обязательных объясняемых агрегатов отсутствуют components/provenance;
- у обязательных денежных inputs отсутствует currency;
- mixed currencies;
- `price_per_unit <= 0`;
- `units_per_month_initial < 0`;
- `variable_cost_per_unit < 0`;
- `monthly_churn_rate < 0` or `monthly_churn_rate > 1`;
- `monthly_retention_rate < 0` or `monthly_retention_rate > 1`;
- churn и retention несогласованы;
- `growth_rate_monthly < 0`;
- `acquisition_cost_per_customer < 0`;
- `acquisition_cost_per_customer = 0`, когда бюджет платного привлечения больше нуля;
- любой компонент OPEX меньше нуля;
- `founding_capital < 0`;
- `capex_initial < 0`;
- `effective_tax_rate < 0` or `effective_tax_rate > 1`;
- `projection_months < 1` or `projection_months > 60`;
- `target_runway_months > projection_months`, когда запрошены target-risk metrics.

Warnings должны записываться, но расчёт может продолжаться в следующих случаях:

- gross margin вне profile sanity range;
- churn вне profile sanity range, но всё ещё между 0 и 1;
- LTV:CAC вне profile sanity range;
- очень длинный CAC payback;
- break-even не достигнут внутри projection horizon;
- cash не заканчивается внутри projection horizon;
- tax rate отсутствует, поэтому используется pre-tax calculation;
- reliable source без `source_ref`;
- дополнительные revenue streams игнорируются в V1.

## Формулы base-case

Для каждого месяца:

```text
new_paid = marketing_budget / CAC
new_organic = subscribers_start * growth_rate_monthly
churned = subscribers_start * monthly_churn_rate
subscribers_end = max(0, subscribers_start - churned + new_paid + new_organic)
average_subscribers = (subscribers_start + subscribers_end) / 2
```

Revenue и MRR:

```text
recognized_revenue = average_subscribers * price_per_unit
mrr_end = subscribers_end * price_per_unit
```

Costs:

```text
variable_cost = average_subscribers * variable_cost_per_unit
fixed_opex =
    opex_salaries_monthly
  + opex_rent_utilities_monthly
  + opex_software_tools_monthly
  + opex_marketing_monthly
  + opex_other_monthly
total_cost = variable_cost + fixed_opex
```

Monthly cash flow:

```text
operating_profit = recognized_revenue - variable_cost - fixed_opex
tax = max(0, operating_profit) * effective_tax_rate
net_cash_flow = operating_profit - tax
```

Initial cash:

```text
initial_cash_after_capex = founding_capital - capex_initial
```

Cash balance:

```text
cash_balance_month_n = cash_balance_month_n_minus_1 + net_cash_flow
```

Unit economics:

```text
gross_margin_per_subscriber = price_per_unit - variable_cost_per_unit
gross_margin_pct = gross_margin_per_subscriber / price_per_unit
```

Если gross margin меньше или равна нулю, симуляция подписки всё равно выполняется, но LTV, LTV:CAC и CAC payback получают статус unavailable или not applicable с понятными примечаниями.

LTV:

```text
if churn > 0 and gross_margin_per_subscriber > 0:
    ltv = gross_margin_per_subscriber / churn
else:
    ltv = unavailable
```

LTV:CAC:

```text
if ltv is available and CAC > 0:
    ltv_to_cac_ratio = ltv / CAC
else:
    ltv_to_cac_ratio = unavailable or not_applicable
```

CAC payback:

```text
if CAC > 0 and gross_margin_per_subscriber > 0:
    cac_payback_months = CAC / gross_margin_per_subscriber
else:
    cac_payback_months = unavailable or not_applicable
```

Operating break-even:

```text
break_even_month = first month where net_cash_flow > 0
```

Capital payback:

```text
payback_period_months =
    first month where cash_balance >= initial_cash_after_capex
```

Runway:

Runway рассчитывается по моменту пересечения cash ниже нуля, а не по first-month burn.

Если cash опускается ниже нуля между двумя month-end balances:

```text
runway = completed_months_before_crossing
        + previous_positive_cash / monthly_cash_drop
```

Пример:

```text
month 3 cash = 1,000
month 4 cash = -2,000
monthly cash drop = 3,000
runway = 3 + 1,000 / 3,000 = 3.33 months
```

Если cash никогда не опускается ниже нуля внутри projection horizon:

```text
runway_months.status = UNAVAILABLE
runway_months.notes = "Cash does not run out within the projection horizon."
```

Projection всё равно должен включать ending cash и метрики вероятности cashout.

Burn multiple:

```text
net_burn = max(0, -net_cash_flow)
net_new_arr = (mrr_end - previous_mrr_end) * 12
burn_multiple = net_burn / net_new_arr
```

Если `net_new_arr <= 0`, burn multiple unavailable для этой строки.

## Контракт рассчитанных выходных данных

Секция `subscription_recurring` внутри `computed` должна включать:

```text
status
calculation_context
inputs_used
summary
monthly_rows
tornado
monte_carlo
warnings
errors
timing
```

Точные имена полей можно уточнить во время реализации, но семантические секции должны сохраниться.

### Calculation Context

Использовать и расширять `CalculationContext` по необходимости:

```text
calculator_version
input_revision
projection_months
monte_carlo_runs
random_seed
fx_rate_date = None in V1
fx_rate_refs = []
warnings
```

Timing metadata должны фиксировать прошедшие миллисекунды для:

```text
base_case_elapsed_ms
tornado_elapsed_ms
monte_carlo_elapsed_ms
total_elapsed_ms
```

Калькулятор фиксирует timing. UI/orchestrator решает, предлагать ли меньшее количество Monte Carlo runs.

### Inputs Used

Калькулятор должен записывать нормализованные inputs, которые он потребил:

```text
path
value
unit
currency
source
source_ref
confidence
status
has_components
range_source
```

Это позволяет последующему critic/report code рассуждать о качестве входных данных и надёжности output без реконструкции того, что использовал калькулятор.

### Summary Metrics

Сохранять скалярные сводные метрики как `Parameter[...]`:

```text
ending_subscribers
ending_mrr
ending_cash
gross_margin_pct
gross_margin_per_subscriber
ltv
ltv_to_cac_ratio
cac_payback_months
break_even_month
payback_period_months
runway_months
median_burn_multiple
```

Денежные метрики должны использовать shared input currency.

Confidence должен наследоваться так, как описано в разделе «Уверенность рассчитанных значений».

### Monthly Rows

Сохранять детерминированную месячную таблицу base-case в `computed` как bounded rows.

Hard limit:

```text
projection_months <= 60
```

Рекомендуемые поля строки:

```text
month
subscribers_start
new_paid
new_organic
churned
net_adds
subscribers_end
mrr_end
recognized_revenue
variable_cost
fixed_opex
total_cost
tax
net_cash_flow
cash_balance
burn_multiple
```

Поля monthly row могут быть обычными типизированными числами.

### Compatibility Fields

Для совместимости также заполнять существующие flat fields `ComputedMetrics`, где возможно:

```text
monthly_revenue_projection = [row.recognized_revenue]
monthly_costs_projection = [row.total_cost]
monthly_net_cash_projection = [row.cash_balance]
break_even_month = summary.break_even_month.value
runway_months = summary.runway_months.value
ltv = summary.ltv.value
ltv_to_cac_ratio = summary.ltv_to_cac_ratio.value
payback_period_months = summary.payback_period_months.value
```

Примечание: несмотря на legacy name `monthly_net_cash_projection`, существующий код использовал это поле как projection cash balance. Если поле позже будет переиспользовано, миграцию нужно делать аккуратно.

## Уверенность рассчитанных значений

Скалярные рассчитанные метрики наследуют confidence от релевантных high-impact inputs.

Правило V1:

```text
computed confidence = minimum confidence among relevant high-impact inputs
```

Обоснование:

- output не должен быть надёжнее самого слабого важного input;
- правило консервативно и его легко объяснить critic/planner;
- слабые drivers видны для последующих уточнений.

Примеры:

```text
runway_months depends on revenue, churn, CAC, OPEX, capital, capex
weakest relevant input confidence = 0.45
runway_months.confidence = 0.45
```

Computed metrics также могут включать notes с перечислением low-confidence drivers.

Если у обязательного/high-impact input отсутствует confidence, расчёт блокируется до вычисления output confidence.

## Политика неопределённости

Вывод диапазона неопределённости должен быть явным и централизованным. Рекомендуемое место:

```text
src/venturescope/contracts/uncertainty.py
```

или, если contracts пока не должны владеть этой логикой:

```text
src/venturescope/calculators/uncertainty.py
```

Предпочтительная политика V1:

```text
if parameter.valid_range is present:
    use valid_range
elif parameter.confidence is present:
    derive relative range from confidence
else:
    range unavailable
```

Confidence-to-range policy:

```text
confidence >= 0.8 -> +/- 10%
confidence >= 0.6 -> +/- 25%
confidence >= 0.4 -> +/- 50%
confidence < 0.4  -> +/- 100%
confidence missing -> no automatic range
```

Представлять явно, например:

```python
CONFIDENCE_RELATIVE_RANGE_POLICY = (
    ConfidenceRange(min_confidence=0.8, relative_delta=0.10),
    ConfidenceRange(min_confidence=0.6, relative_delta=0.25),
    ConfidenceRange(min_confidence=0.4, relative_delta=0.50),
    ConfidenceRange(min_confidence=0.0, relative_delta=1.00),
)
```

Границы:

- rate fields, такие как churn и tax, должны оставаться в пределах `0..1`;
- growth должен оставаться `>= 0`;
- money и count fields должны оставаться `>= 0`.

Источник диапазона должен записываться:

```text
valid_range
confidence_policy
unavailable
```

Базовый расчёт всегда использует `Parameter.value`; диапазоны неопределённости используются только для tornado и Monte Carlo.

## Tornado-анализ

Tornado отвечает на вопрос:

```text
Which uncertain inputs most affect the result?
```

V1 должен запускать tornado для high-impact parameters, у которых есть uncertainty ranges.

Для каждого параметра:

1. Запустить base-case.
2. Переопределить один parameter low value.
3. Переопределить тот же parameter high value.
4. Записать влияние на ending cash, runway и break-even month.

Рекомендуемые поля сохраняемой строки:

```text
parameter_path
base_value
low_value
high_value
range_source
ending_cash_low
ending_cash_high
runway_low
runway_high
break_even_month_low
break_even_month_high
impact_score
```

Результат tornado должен храниться в `BusinessDocument.computed.subscription_recurring`, потому что он компактен и полезен для critic/reporting.

## Monte Carlo-анализ

Monte Carlo отвечает на вопрос:

```text
How risky is the projection overall when uncertain inputs move together?
```

V1 использует triangular distributions, выведенные из диапазонов low/base/high.

Политика распределений:

```text
price_per_unit -> triangular
variable_cost_per_unit -> triangular
growth_rate_monthly -> triangular
monthly_churn_rate -> triangular, bounded 0..1
acquisition_cost_per_customer -> triangular
opex_* -> triangular
capex_initial -> triangular if uncertainty range is available
founding_capital -> do not vary unless it is an uncertain assumption
```

Triangular distribution предпочтительно для V1, потому что его легко объяснить:

```text
low / most likely / high
```

Будущие версии могут использовать lognormal или другие асимметричные распределения для CAC и других naturally skewed variables.

Monte Carlo должен быть воспроизводимым:

```text
same inputs + same random_seed + same runs -> same summary
```

Не хранить сырые simulation samples. Хранить только summary results.

Рекомендуемая сохраняемая сводка:

```text
simulations_count
random_seed
target_runway_months
probability_cashout_within_projection
probability_cashout_before_target
probability_break_even_before_cashout
runway_p10
runway_p50
runway_p90
ending_cash_p10
ending_cash_p50
ending_cash_p90
break_even_month_p10
break_even_month_p50
break_even_month_p90
parameters_varied
warnings
```

Если `target_runway_months` отсутствует:

```text
probability_cashout_before_target = None
warning = "Target runway was not provided, so cash-out-before-target risk was not calculated."
```

Всё равно рассчитывать:

```text
probability_cashout_within_projection
```

## Граница critic

Critic запускается после калькулятора.

Critic не должен заново реализовывать deterministic formulas построчно. Он может доверять формулам калькулятора как domain code.

Critic должен проверять:

- достаточно ли поддержаны high-impact inputs;
- влияют ли low-confidence parameters на важные outputs;
- нарушены ли profile sanity ranges;
- выглядят ли outputs подозрительно относительно inputs;
- происходит ли break-even после cashout или есть ли другие конфликты в summary narratives;
- не слишком ли оптимистичны выводы по burn multiple, LTV:CAC или runway;
- какие parameters planner должен уточнить следующими.

Critic нужен доступ к:

- inputs used;
- validation warnings/errors;
- base-case summary;
- monthly rows;
- tornado result;
- Monte Carlo summary;
- calculation context and timing.

Critic output должен относиться к conversation/workflow state или report artifact, а не к `BusinessDocument.computed`.

## Будущие версии

### V2

- Годовой биллинг и timing prepaid cash-flow.
- Годовая скидка.
- Отложенная выручка.
- План найма и monthly OPEX schedule.
- FX conversion через rates API.
- Реализация critic.
- Quality gates planner для components и confidence.

### V3

- CAC saturation / marketing efficiency curve.
- Сценарии ценовой эластичности.
- Более богатые Monte Carlo distributions помимо triangular.
- Несколько потоков выручки.
- Дополнительные profile-specific calculators: marketplace, project contract, transactional retail и unit production.

## Первый implementation slice

Рекомендуемая первая реализация:

1. Contracts:
   - добавить `ParameterStatus.UNAVAILABLE`;
   - добавить `ParameterStatus.NOT_APPLICABLE`;
   - задокументировать каждое значение `ParameterStatus`;
   - добавить computed models, специфичные для подписки;
   - добавить explicit uncertainty policy.

2. Calculator:
   - чистый `subscription_recurring` calculator без Pandas и Streamlit;
   - извлечение и валидация входных данных;
   - детерминированные monthly rows;
   - summary metrics как `Parameter[...]`;
   - наследование confidence;
   - tornado по `valid_range` / confidence-derived range;
   - Monte Carlo triangular summary с явными seed и runs;
   - timing metadata.

3. Tests:
   - блокирует отсутствие обязательных входных данных;
   - блокирует fallback defaults для high-impact inputs;
   - блокирует missing confidence для обязательных/high-impact inputs;
   - блокирует mixed currencies;
   - блокирует missing currency;
   - блокирует missing components для explained aggregates;
   - рассчитывает известный base-case;
   - выводит churn из retention;
   - обнаруживает конфликт churn/retention;
   - обрабатывает churn `0`, делая LTV unavailable;
   - обрабатывает отрицательную gross margin, делая unit economics unavailable;
   - рассчитывает runway crossing interpolation;
   - заполняет monthly rows и compatibility fields;
   - вычисляет output confidence как минимальную confidence среди релевантных inputs;
   - выводит confidence ranges из explicit policy;
   - производит воспроизводимые Monte Carlo summaries с тем же seed.
