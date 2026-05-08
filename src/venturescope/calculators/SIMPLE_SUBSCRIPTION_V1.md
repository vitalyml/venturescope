# Simple Subscription V1

Дата фиксации: 2026-05-06

Этот документ фиксирует продуктовую и расчетную семантику простой подписочной модели
для `subscription_recurring`. Цель документа - не описать полноценный subscription
accounting engine, а зафиксировать честную ограниченную V1-модель, которую можно
объяснить пользователю и безопасно использовать для ранней оценки бизнеса.

Главное правило:

> Simple Subscription V1 должна быть менее амбициозной, но честной. Если модель
> чего-то не считает, она блокирует расчет или явно предупреждает, а не молча
> делает вид, что все учтено.

## Назначение

Simple Subscription V1 - это monthly-equivalent cash survival model.

Главный вопрос калькулятора:

```text
Доживет ли бизнес по деньгам до операционной самодостаточности?
```

Вторичные вопросы:

```text
Выглядит ли unit economics приемлемо?
Когда операционный cash-flow становится положительным?
Сколько дополнительного капитала нужно, чтобы не уйти ниже нуля?
Какие inputs сильнее всего влияют на survival?
```

Это означает, что runway, cash-out, minimum capital required и funding gap важнее,
чем красивый standalone `break_even_month`.

## Область V1

V1 моделирует одного "среднего" подписчика в monthly-equivalent представлении.

Поддерживается:

- один monthly-equivalent revenue stream;
- один средний `monthly_arpu`;
- один средний `variable_cost_per_subscriber_month`;
- один общий `monthly_logo_churn_rate`;
- paid acquisition через `monthly_marketing_spend / cac_per_paid_subscriber`;
- optional organic adds как фиксированное число новых подписчиков в месяц;
- upfront `capex_initial` в month 0;
- `launch_horizon_months` как pre-revenue months;
- flat monthly OPEX по категориям;
- tax только на положительную taxable profit;
- deterministic monthly rows;
- tornado sensitivity;
- Monte Carlo risk summary;
- survival metrics и обязательные narrative warnings.

Не поддерживается в V1:

- несколько revenue streams как расчетная сущность;
- annual/prepaid cash timing;
- deferred revenue;
- refunds;
- discounts and coupons;
- trials and trial conversion;
- plan mix;
- monthly/annual/premium plans;
- cohort retention curves;
- separate churn by plan;
- CAC saturation or marketing efficiency curves;
- hiring plan or monthly OPEX schedule;
- CAPEX schedule;
- FX conversion;
- scenario trees for management decisions.

Если `BusinessDocument` содержит несколько revenue streams, Simple V1 не должна
молча считать только первый stream как будто остальные учтены. Допустимые политики:

1. Заблокировать расчет с explicit error.
2. Потребовать выбрать один primary stream.
3. Считать только primary stream, но вернуть critical warning, который UI/report
   обязан показать.

Предпочтительная политика: блокировать расчет или требовать primary stream.

## Основная семантика

### Cash survival first

Калькулятор должен разделять смысл метрик:

- cash-flow отвечает на вопрос "когда закончатся деньги";
- P&L отвечает на вопрос "когда деятельность стала прибыльной";
- unit economics отвечает на вопрос "окупается ли клиент";
- payback отвечает на вопрос "когда вернули вложения".

В Simple V1 monthly-equivalent cash and recognized revenue могут совпадать, потому
что annual/prepaid billing не моделируется. Но названия и пояснения не должны
закреплять ошибочную семантику для будущей multi-plan модели.

### Monthly-equivalent subscriber

V1 не знает реальных subscription plans. Она считает средний активный subscription
unit:

```text
monthly_arpu
variable_cost_per_subscriber_month
monthly_logo_churn_rate
```

Blended ARPU, blended gross margin и blended LTV являются outputs/normalized
inputs простой модели, а не доказательством, что несколько plans реально
агрегированы.

### Launch horizon

`launch_horizon_months` означает:

```text
number of pre-revenue months before paid revenue starts
```

Month 0 не является pre-launch месяцем. Это только точка инициализации cash:

```text
month 0 = starting capital received and upfront CAPEX paid
month 1..launch_horizon_months = pre-launch operating months
month launch_horizon_months + 1 = first operating revenue month
```

Если `launch_horizon_months = 4`, то первые 4 месяца после month 0:

- paid revenue = 0;
- new paid subscribers = 0;
- active paid subscribers = 0;
- churned subscribers = 0;
- marketing spend может быть 0 или отдельным pre-launch budget, если он явно задан;
- fixed OPEX applies;
- cash balance decreases.

В простой V1, если отдельный pre-launch marketing budget не задан, нужно явно
зафиксировать выбранную политику:

- либо marketing spend считается частью flat OPEX и применяется pre-launch;
- либо marketing spend начинается только после launch.

Предпочтительная политика для консервативной survival-модели: flat OPEX, включая
marketing spend, применяется в pre-launch months, если пользователь не указал
иное.

`break_even_month` и `cash_out_month` считаются от month 0/today, а не от launch
month. Иначе runway будет выглядеть лучше, чем есть.

`active_subscribers_initial` инициализирует `subscribers_start` в первом
operating revenue month, а не в month 0, если `launch_horizon_months > 0`.

Если у бизнеса уже есть платные подписчики сегодня, но также задан pre-revenue
launch horizon, это неоднозначный input. В Simple V1 нужно либо:

- поставить `launch_horizon_months = 0`; либо
- вручную задать `active_subscribers_initial` как ожидаемое количество платных
  подписчиков на дату запуска; либо
- заблокировать расчет и попросить уточнить, что означает launch horizon.

### CAPEX

`capex_initial` считается upfront суммой в month 0:

```text
opening_cash = starting_capital - capex_initial
```

Это консервативно и понятно. CAPEX schedule не моделируется в V1.

### OPEX

V1 использует flat monthly OPEX categories:

```text
opex_salaries
opex_rent_utilities
opex_software_tools
opex_marketing
opex_other
```

`opex_marketing` должен быть отдельным, потому что он одновременно:

- является cash expense;
- определяет growth через CAC.

Остальные OPEX считаются fixed operating expenses.

Для `core.opex_salaries_monthly` используемый диапазон неопределенности:

```text
valid_range = $800-$4,000 per month
```

V1 должна явно предупреждать:

```text
OPEX is modeled as flat monthly spend; hiring ramps and step costs are not modeled.
```

## Growth

Главный V1 growth mode:

```text
new_paid_subscribers = monthly_marketing_spend / cac_per_paid_subscriber
```

Optional:

```text
organic_new_subscribers_per_month
```

Не рекомендуется в V1 использовать percentage organic growth от current subscribers,
потому что на ранних стадиях это часто создает неочевидный compounding и плохо
объясняется пользователю.

Нельзя одновременно использовать independent `new_subscribers_per_month` и
`marketing_spend / CAC` как два источника paid growth. Это приведет к double
counting.

`monthly_marketing_spend` - controllable management input.

`cac_per_paid_subscriber` - uncertain market/unit economics input.

В tornado и Monte Carlo по умолчанию нужно варьировать CAC при фиксированном
marketing spend. Marketing spend варьируется только в explicit scenarios или если
пользователь явно помечает его как uncertain.

## Churn

Для Simple V1 выбран общий churn.

Поле должно означать:

```text
monthly_logo_churn_rate = share of active subscribers lost each month
```

Формула:

```text
churned = subscribers_start * monthly_logo_churn_rate
```

V1 не моделирует:

- different churn by plan;
- annual renewal cliffs;
- cohort age retention;
- reactivation;
- involuntary churn;
- pause/resume subscriptions.

Если annual/prepaid plans будут поддержаны позже, их нельзя просто прогонять через
этот monthly churn без отдельной renewal semantics.

## Monthly Row Формулы

Month 0:

```text
opening_cash = starting_capital - capex_initial
cash_balance_month_0 = opening_cash
```

Month 0 is not counted as a projection month. It is the initial cash state before
month 1.

Для pre-launch months:

```text
subscribers_start = 0
subscribers_end = 0
cash_collected = 0
recognized_revenue = 0
new_paid_subscribers = 0
new_organic_subscribers = 0
churned = 0
net_adds = 0
mrr_end = 0
variable_cost = 0
fixed_opex = sum(flat monthly opex categories)
tax = 0
net_cash_flow = cash_collected - fixed_opex
cash_balance = previous_cash_balance + net_cash_flow
```

Для operating months:

```text
if this is the first operating month:
    subscribers_start = active_subscribers_initial
else:
    subscribers_start = previous_month.subscribers_end

new_paid_subscribers = monthly_marketing_spend / cac_per_paid_subscriber
new_organic_subscribers = organic_new_subscribers_per_month
churned = subscribers_start * monthly_logo_churn_rate
net_adds = new_paid_subscribers + new_organic_subscribers - churned
subscribers_end = max(0, subscribers_start + net_adds)
average_subscribers = (subscribers_start + subscribers_end) / 2

mrr_end = subscribers_end * monthly_arpu
cash_collected = average_subscribers * monthly_arpu
recognized_revenue = average_subscribers * monthly_arpu
variable_cost = average_subscribers * variable_cost_per_subscriber_month
fixed_opex = sum(flat monthly opex categories)

taxable_profit = recognized_revenue - variable_cost - fixed_opex
tax = max(0, taxable_profit) * effective_tax_rate

total_cost = variable_cost + fixed_opex + tax
net_cash_flow = cash_collected - total_cost
cash_balance = previous_cash_balance + net_cash_flow
```

In Simple V1:

```text
cash_collected == recognized_revenue
```

Это должно быть явно объяснено как simplification, а не как accounting rule для
annual/prepaid подписок.

## Summary Metrics

### Operating break-even

Definition:

```text
first month where monthly operating net cash flow >= 0
```

Простое объяснение:

```text
Месяц, в котором бизнес перестал сжигать деньги на операционном cash-flow.
Это не означает, что бизнес вернул стартовые вложения.
```

Если cash-out происходит раньше break-even, UI/report должен писать это явно:

```text
Operating break-even is month 17, but projected cash-out is month 6.
```

### Runway

Definition:

```text
number of months until cash_balance falls below 0
```

Можно использовать interpolation внутри месяца, если cash crosses zero between
monthly rows.

Простое объяснение:

```text
Сколько месяцев бизнес может работать до отрицательного остатка денег.
```

### Cash-out month

Definition:

```text
first month where cash_balance < 0
```

Простое объяснение:

```text
Первый месяц, когда денег становится меньше нуля.
```

### Minimum capital required

Definition:

```text
minimum starting capital needed so projected cash balance never goes below 0
within the selected survival horizon
```

For a fixed projection:

```text
minimum_capital_required = starting_capital + abs(min_projected_cash_balance)
if min_projected_cash_balance < 0
else starting_capital
```

Простое объяснение:

```text
Сколько стартового капитала нужно, чтобы модель ни разу не ушла ниже нуля.
```

### Funding gap to break-even

Definition:

```text
additional capital needed to survive until operating break-even
```

Formula when operating break-even exists within projection:

```text
cash_balance_through_break_even =
    [cash_balance_month_0] + [
        row.cash_balance
        for row in monthly_rows
        if row.month <= break_even_month
    ]

min_cash_through_break_even = min(cash_balance_through_break_even)

funding_gap_to_break_even = max(0, -min_cash_through_break_even)
```

This is additional capital, not total required starting capital.

If operating break-even is unavailable within projection, this metric is
`UNAVAILABLE`. The calculator may separately expose
`funding_gap_to_projection_end`, but it must not label that value as funding gap
to break-even.

Простое объяснение:

```text
Сколько дополнительных денег нужно, чтобы дожить именно до месяца, когда
операционный cash-flow становится положительным.
```

### Target buffer capital

Definition:

```text
recommended capital with safety buffer
```

Default V1 policy:

```text
minimum_capital_required + 3 months fixed OPEX
```

Formula:

```text
target_buffer_capital =
    minimum_capital_required + (3 * fixed_opex_monthly)
```

The chosen policy must be visible in output. Percentage buffers such as `* 1.2`
or `* 1.3` are allowed only as future scenario/report variants, not as the V1
default.

Простое объяснение:

```text
Минимум нужен, чтобы не уйти ниже нуля. Буфер нужен, чтобы модель не умерла от
небольшого отклонения CAC, churn, price or OPEX.
```

### Payback / cash recovery

This is not the same as operating break-even.

Definition:

```text
first month where cash_balance returns to opening or starting capital threshold
```

V1 may expose this as `payback_month` or `cash_recovery_month`, but it must be
clearly separated from `break_even_month`.

## Unit Economics

### Unit gross margin

Definition:

```text
unit_gross_margin_pct =
    (monthly_arpu - variable_cost_per_subscriber_month) / monthly_arpu
```

If `monthly_arpu <= 0`, gross margin is `UNAVAILABLE`.

Fixed OPEX must not be included in gross margin. Fixed OPEX affects operating
margin and cash-flow, not unit gross margin.

### LTV

Simple V1 uses steady-state gross-profit LTV:

```text
gross_profit_per_subscriber_month =
    monthly_arpu - variable_cost_per_subscriber_month

ltv = gross_profit_per_subscriber_month / monthly_logo_churn_rate
```

Equivalent:

```text
ltv = monthly_arpu * unit_gross_margin_pct * (1 / monthly_logo_churn_rate)
```

If `monthly_logo_churn_rate <= 0`, LTV is `UNAVAILABLE`, not infinity.

Required explanation:

```text
This is steady-state gross-profit LTV, not cash LTV and not cohort-based LTV.
```

### LTV:CAC

Definition:

```text
ltv_to_cac = ltv / cac_per_paid_subscriber
```

If CAC is missing, zero, or not applicable, metric is `UNAVAILABLE` or
`NOT_APPLICABLE`.

### CAC payback

Definition:

```text
cac_payback_months =
    cac_per_paid_subscriber / gross_profit_per_subscriber_month
```

If monthly gross profit <= 0, CAC payback is `UNAVAILABLE`.

Required explanation:

```text
CAC payback is based on gross profit, not revenue.
```

## Taxes

Tax is charged only on positive taxable profit:

```text
taxable_profit = recognized_revenue - variable_cost - fixed_opex
tax = max(0, taxable_profit) * effective_tax_rate
```

Tax participates in cash-flow:

```text
net_cash_flow = cash_collected - variable_cost - fixed_opex - tax
```

In Simple V1, tax timing is simplified because cash collected and recognized
revenue are monthly-equivalent. Future annual/prepaid models may need separate
tax timing assumptions.

## Sensitivity And Risk

### Tornado

Tornado should answer:

```text
Which uncertain inputs most affect survival?
```

Primary ranking metric:

```text
minimum_capital_required impact
```

Secondary metrics:

```text
ending_cash impact
runway_months impact
cash_out_month impact
break_even_month impact
```

Reason:

```text
If the calculator is primarily a cash survival model, the best sensitivity
question is "which input changes the amount of money required to survive?"
```

### Monte Carlo

Monte Carlo should answer:

```text
How risky is this projection when uncertain unit economics move together?
```

Default varied inputs:

```text
monthly_arpu
variable_cost_per_subscriber_month
monthly_logo_churn_rate
cac_per_paid_subscriber
```

Optional varied inputs only when explicit uncertainty is present:

```text
capex_initial
opex_salaries
opex_rent_utilities
opex_software_tools
opex_other
```

Do not vary by default:

```text
starting_capital
monthly_marketing_spend
projection_months
launch_horizon_months
```

Rationale:

- starting capital and marketing budget are management choices;
- CAC, churn, price and variable cost are market/unit uncertainty;
- mixing all assumptions by default makes risk output harder to interpret.

Recommended runs:

```text
interactive mode: 1,000+
report mode: 5,000 to 10,000+
```

500 runs are acceptable for a quick smoke check, but too noisy for stable p05/p95
interpretation.

Required Monte Carlo outputs:

```text
probability_cashout_within_projection
probability_break_even_before_cashout
ending_cash_p05/p50/p95 or p10/p50/p90
runway_p05/p50/p95 or p10/p50/p90
minimum_capital_required_p05/p50/p95 or p10/p50/p90
parameters_varied
random_seed
runs
warnings
```

## Validation Policy

The calculator should distinguish blocking errors from warnings.

### Blocking Errors

Calculation should not produce normal summary output when any of these are true:

- missing starting capital;
- missing monthly ARPU;
- missing variable cost per subscriber month;
- missing churn;
- missing fixed OPEX;
- missing CAPEX if the model requires explicit startup cash use;
- invalid `monthly_arpu <= 0`;
- invalid `variable_cost_per_subscriber_month < 0`;
- invalid `monthly_logo_churn_rate < 0`;
- invalid `monthly_logo_churn_rate >= 1`;
- paid acquisition selected without CAC;
- paid acquisition selected without marketing spend;
- invalid `cac_per_paid_subscriber <= 0`;
- mixed currencies;
- multiple revenue streams in Simple V1 without explicit primary stream selection;
- annual/prepaid stream passed into Simple V1 as if timing were supported;
- ambiguous launch horizon semantics.
- `launch_horizon_months > 0` combined with current paid subscribers when it is
  unclear whether `active_subscribers_initial` means subscribers today or
  subscribers at launch.

When blocked, result status should be `ERROR` and output should contain explicit
errors. It should not fill summary with zeros or misleading partial metrics.

### Warnings

Calculation may proceed with warnings for:

- low-confidence inputs;
- missing valid ranges for sensitivity;
- Monte Carlo runs too low for stable tails;
- CAPEX modeled upfront;
- OPEX modeled as flat monthly spend;
- CAC modeled as constant over projection;
- channel saturation not modeled;
- tax timing simplified;
- cohort retention not modeled;
- annual/prepaid billing not modeled;
- break-even occurs after cash-out;
- minimum capital required is greater than starting capital;
- cash-out probability is high.

## Required Narrative Explanations

Metric outputs should include definitions or generated narrative flags so UI/report
does not need to reinvent the interpretation.

Minimum explanation fields:

```text
metric_name
plain_english_definition
interpretation
warning_level
related_metric_paths
```

Required explanations:

```text
Operating break-even:
First month where monthly operating cash-flow becomes positive. This does not
mean the business has recovered its initial investment.

Runway:
Estimated time until cash balance falls below zero under this projection.

Cash-out month:
First month where projected cash balance is negative.

Minimum capital required:
Starting capital needed so projected cash balance never goes below zero within
the selected survival horizon.

Funding gap to break-even:
Additional capital needed to survive until operating break-even.

LTV:
Steady-state gross-profit LTV based on ARPU, gross margin and churn. Not
cohort-based.

CAC payback:
Months to recover CAC from gross profit, not revenue.

MRR:
Monthly-equivalent recurring revenue. Prepaid annual cash timing is not modeled
in Simple V1.

Monte Carlo:
Risk simulation over uncertain unit economics, not over all management decisions.
```

Critical narrative flags should be generated when:

- `cash_out_month < break_even_month`;
- `minimum_capital_required > starting_capital`;
- `ltv_to_cac < 3`;
- `cac_payback_months > lifetime_months`;
- `probability_cashout_within_projection > 0.5`;
- multiple streams are ignored or unsupported;
- annual/prepaid billing is present but unsupported.

## Naming Guidance

Avoid names that imply unsupported semantics.

Prefer normalized Simple V1 names:

```text
monthly_arpu
variable_cost_per_subscriber_month
active_subscribers_initial
monthly_logo_churn_rate
monthly_marketing_spend
cac_per_paid_subscriber
organic_new_subscribers_per_month
cash_collected
recognized_revenue
net_cash_flow
cash_balance
cash_balance_projection
net_cash_flow_projection
minimum_capital_required
funding_gap_to_break_even
target_buffer_capital
```

Be careful with legacy/generic names:

```text
price_per_unit
units_per_month_initial
revenue_streams
monthly_net_cash_projection
break_even_month
```

If legacy fields must remain for compatibility, computed output should expose
normalized `inputs_used` so downstream critic/report code can reason about the
actual semantics consumed by the calculator.

## Compatibility With Current Contract

The current `BusinessDocument` uses generic `revenue_streams[]` fields. Simple V1
can map the first selected primary stream to normalized inputs:

```text
revenue_streams[primary].price_per_unit -> monthly_arpu
revenue_streams[primary].variable_cost_per_unit -> variable_cost_per_subscriber_month
revenue_streams[primary].units_per_month_initial -> active_subscribers_initial
customer_dynamics.monthly_churn_rate -> monthly_logo_churn_rate
customer_dynamics.acquisition_cost_per_customer -> cac_per_paid_subscriber
cost_structure.opex_marketing -> monthly_marketing_spend
cost_structure.opex_salaries -> opex_salaries
cost_structure.opex_rent_utilities -> opex_rent_utilities
cost_structure.opex_software_tools -> opex_software_tools
cost_structure.opex_other -> opex_other
```

This mapping must be recorded in `inputs_used`.

If more than one revenue stream exists, Simple V1 should not silently aggregate
or silently ignore. It should require explicit primary stream semantics or return
a blocking error.

## Future Versions

Future versions can add:

### V2

- explicit subscription plans;
- annual/prepaid billing;
- cash collections vs recognized revenue;
- deferred revenue;
- annual renewal rate;
- plan mix;
- simple refunds;
- pre-launch marketing policy;
- OPEX/hiring schedule.

### V3

- cohort retention curves;
- CAC saturation curves;
- channel-level acquisition;
- expansion/contraction revenue;
- trials and conversion;
- price elasticity scenarios;
- scenario trees for controllable management decisions;
- richer Monte Carlo distributions.

These future features should not be partially implied by Simple V1 outputs.
