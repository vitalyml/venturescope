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
# # `contracts` — демонстрация модуля
#
# | # | Тема |
# |---|------|
# | 1 | `Parameter[T]` — обёртка бизнес-значения с провенансом |
# | 2 | Компонентный параметр (`components` + `aggregation`) |
# | 3 | `BusinessDocument` — структура и полнота |
# | 4 | Политика записи: кто может менять какие пути |
# | 5 | `apply_schema_patch` — принятый и отклонённый патч |
# | 6 | Uncertainty policy: `confidence` → диапазон |
# | 7 | Полный прогон `calculate_subscription_recurring` |

# %%
import pandas as pd
from IPython.display import display

from venturescope.contracts import (
    BusinessDocument, CoreSchema, CustomerDynamics, RevenueStream,
    Parameter, AtomicParameter, ParameterComponent,
    ParameterStatus, ParameterAggregation, SourceType,
    SchemaActor, BusinessSchemaPatch, FieldPatch, apply_schema_patch,
    build_uncertainty_range, combine_confidences,
    CONFIDENCE_WIDTH_BANDS,
)
from venturescope.contracts.ownership import actor_can_write
from venturescope.calculators.subscription_recurring import calculate_subscription_recurring

print('imports OK')

# %% [markdown]
# ## 1. Parameter — жизненный цикл значения
#
# `Parameter[T]` оборачивает любое бизнес-значение.  
# Ключевые поля: `value`, `status`, `source`, `confidence`, `currency`.

# %%
examples = [
    ('price_per_unit',    Parameter[float]()),
    ('churn_rate',        Parameter[float](
        value=0.04, status=ParameterStatus.FOUND,
        source=SourceType.USER, confidence=0.85,
    )),
    ('market_size',       Parameter[float](
        value=1_000_000.0, status=ParameterStatus.FOUND_LOW_CONFIDENCE,
        source=SourceType.WEB, confidence=0.4, source_ref='industry report',
    )),
    ('industry_avg_deal', Parameter[float](
        value=500.0, status=ParameterStatus.FALLBACK_DEFAULT,
        source=SourceType.DEFAULT, confidence=0.5,
    )),
    ('ltv',               Parameter[float](
        value=650.0, status=ParameterStatus.CALCULATED,
        source=SourceType.CALCULATED, confidence=0.72,
    )),
]

pd.DataFrame([
    {
        'field':      name,
        'status':     p.status.value,
        'value':      p.value,
        'source':     p.source.value if p.source else '—',
        'confidence': f'{p.confidence:.0%}' if p.confidence is not None else '—',
    }
    for name, p in examples
])

# %% [markdown]
# ## 2. Компонентный параметр
#
# `Parameter.components` — список `ParameterComponent`, каждый с `AtomicParameter[float]`.  
# Используется для непрозрачных агрегатов (зарплаты, CAPEX).  
# `components_aggregation_valid` сбрасывается в `None` при каждом изменении компонентов через патч.

# %%
salaries = Parameter[float](
    value=8_500.0,
    unit='money/month',
    currency='USD',
    status=ParameterStatus.FOUND,
    source=SourceType.USER,
    confidence=0.95,
    aggregation=ParameterAggregation.SUM,
    components=[
        ParameterComponent(
            key='cto',
            label=AtomicParameter[str](value='CTO'),
            value=AtomicParameter[float](value=3_500.0),
        ),
        ParameterComponent(
            key='designer',
            label=AtomicParameter[str](value='Designer (part-time)'),
            value=AtomicParameter[float](value=2_000.0),
        ),
        ParameterComponent(
            key='growth',
            label=AtomicParameter[str](value='Growth marketer'),
            value=AtomicParameter[float](value=3_000.0),
        ),
    ],
)

total = sum(c.value.value for c in salaries.components)
print(f'Aggregate : ${salaries.value:,.0f}/month  (confidence {salaries.confidence:.0%})')
print(f'Sum parts : ${total:,.0f}/month  (diff ${salaries.value - total:+.0f})')
print(f'aggregation_valid: {salaries.components_aggregation_valid}  ← None until explicitly verified')
print()

pd.DataFrame([
    {'key': c.key, 'label': c.label.value, 'salary_usd_month': c.value.value}
    for c in salaries.components
])

# %% [markdown]
# ## 3. BusinessDocument — структура и полнота
#
# `completeness()` считает долю `Parameter`-полей со статусом ≠ `MISSING`.

# %%
empty = BusinessDocument.empty()
print(f'Empty document:       {empty.completeness():.1%}')

named = BusinessDocument(active_profile_name='subscription_recurring')
print(f'Profile name only:    {named.completeness():.1%}')

partial = BusinessDocument(
    active_profile_name='subscription_recurring',
    revenue_streams=[RevenueStream(
        price_per_unit=Parameter[float](
            value=29.0, status=ParameterStatus.FOUND,
            source=SourceType.USER, confidence=0.9, currency='USD',
        ),
    )],
    customer_dynamics=CustomerDynamics(
        monthly_churn_rate=Parameter[float](
            value=0.04, status=ParameterStatus.FOUND,
            source=SourceType.USER, confidence=0.8,
        ),
    ),
)
print(f'price + churn filled: {partial.completeness():.1%}')

print()
print('Top-level fields of BusinessDocument:')
for name, field in BusinessDocument.model_fields.items():
    print(f'  {name:<30} {str(field.annotation)}')

# %% [markdown]
# ## 4. Политика записи (actor ownership)
#
# Каждый `SchemaActor` может писать только в «свои» пути.  
# `SYSTEM` — единственный актор без ограничений.

# %%
path_samples = {
    'active_profile_name':               'profile',
    'core.founding_capital':             'input',
    'revenue_streams[0].price_per_unit': 'input',
    'customer_dynamics':                 'input',
    'computed.subscription_recurring':   'computed',
    'schema_revision':                   'protected',
}

actors = [
    SchemaActor.ROUTER, SchemaActor.ACQUISITION,
    SchemaActor.CALCULATOR, SchemaActor.USER_EDIT, SchemaActor.SYSTEM,
]

rows = []
for path, path_type in path_samples.items():
    row = {'path': path, 'type': path_type}
    for actor in actors:
        row[actor.value] = '✓' if actor_can_write(actor, path) else '✗'
    rows.append(row)

pd.DataFrame(rows).set_index('path')

# %% [markdown]
# ## 5. Патч документа
#
# `apply_schema_patch` — единственный способ изменить `BusinessDocument`.  
# Каждый принятый патч увеличивает `schema_revision`; патч input-полей — также `input_revision`.

# %%
base = BusinessDocument.empty()
print(f'Before : schema_rev={base.schema_revision}, input_rev={base.input_revision}')

# ── Accepted: ACQUISITION fills two input fields ──────────────────────────
result = apply_schema_patch(
    base,
    BusinessSchemaPatch(
        actor=SchemaActor.ACQUISITION,
        reason='user provided price and churn',
        changes=[
            FieldPatch(
                path='revenue_streams[0].price_per_unit',
                payload={'value': 29.0, 'status': 'FOUND', 'source': 'USER',
                         'confidence': 0.9, 'currency': 'USD'},
            ),
            FieldPatch(
                path='customer_dynamics.monthly_churn_rate',
                payload={'value': 0.04, 'status': 'FOUND', 'source': 'USER', 'confidence': 0.8},
            ),
        ],
    ),
)

doc_v1 = result.new_document
print(f'Accepted : {result.accepted}  changed={result.changed_paths}')
print(f'After    : schema_rev={doc_v1.schema_revision}, input_rev={doc_v1.input_revision}')
print(f'  price  = {doc_v1.revenue_streams[0].price_per_unit.value}')
print(f'  churn  = {doc_v1.customer_dynamics.monthly_churn_rate.value}')
print()

# ── Rejected: CALCULATOR tries to write an input field ────────────────────
bad = apply_schema_patch(
    doc_v1,
    BusinessSchemaPatch(
        actor=SchemaActor.CALCULATOR,
        changes=[FieldPatch(path='core.founding_capital', payload={'value': 99_999.0})],
    ),
)
print(f'Rejected : {not bad.accepted}')
print(f'Reason   : {bad.rejected_reason}')
print(f'doc unchanged: schema_rev={bad.new_document.schema_revision}')

# %% [markdown]
# ## 6. Неопределённость: confidence → диапазон
#
# `build_uncertainty_range` переводит `confidence` в диапазон `[low, base, high]`.  
# Используется для tornado-анализа и семплирования в Monte Carlo.  
# Явный `valid_range` перекрывает confidence-политику.

# %%
print('Confidence-band policy:')
display(pd.DataFrame([
    {
        'min_confidence': f'>= {mn:.0%}',
        'half_width': f'+/- {w:.0%}',
        'range on base=100': f'[{100*(1-w):.0f}, 100, {100*(1+w):.0f}]',
    }
    for mn, w in CONFIDENCE_WIDTH_BANDS
]))

print()
print('Derived ranges for base=100, lower_bound=0:')
for conf in [0.90, 0.70, 0.50, 0.30]:
    r = build_uncertainty_range(base=100.0, confidence=conf, lower_bound=0.0)
    print(f'  conf={conf:.0%}  [{r.low:.1f}, {r.base:.1f}, {r.high:.1f}]  ({r.source.value})')

print()
r2 = build_uncertainty_range(base=100.0, confidence=0.3, valid_range=(80.0, 120.0))
print(f'  valid_range=(80,120) + conf=30%  [{r2.low:.1f}, {r2.base:.1f}, {r2.high:.1f}]  ({r2.source.value})')
print('  ^ explicit valid_range wins over confidence policy')

print()
combined = combine_confidences([0.9, 0.7, None, 0.8])
print(f'combine_confidences([0.9, 0.7, None, 0.8]) = {combined}  (min of non-None values)')


# %% [markdown]
# ## 7. Полный прогон: BusinessDocument → калькулятор
#
# Строим полностью заполненный документ и запускаем `calculate_subscription_recurring`.  
# Калькулятор пишет результат через `apply_schema_patch(actor=CALCULATOR)` в `computed.subscription_recurring`.

# %%
def _p(value, *, confidence=0.85, currency=None):
    """DOCUMENT-sourced parameter — bypasses USER/DEFAULT component requirement."""
    return Parameter(
        value=value,
        status=ParameterStatus.FOUND,
        source=SourceType.DOCUMENT,
        source_ref="founders' estimate",
        confidence=confidence,
        currency=currency,
    )


doc = BusinessDocument(
    active_profile_name='subscription_recurring',
    core=CoreSchema(
        founding_capital=_p(20_000, currency='USD'),
        capex_initial=_p(0, currency='USD'),
        opex_salaries_monthly=_p(5_000, currency='USD'),
        opex_rent_utilities_monthly=_p(400, currency='USD'),
        opex_software_tools_monthly=_p(200, currency='USD'),
        opex_marketing_monthly=_p(1_000, currency='USD'),
        opex_other_monthly=_p(150, currency='USD'),
        effective_tax_rate=_p(0.20, confidence=0.95),
        target_runway_months=_p(18, confidence=1.0),
    ),
    revenue_streams=[RevenueStream(
        price_per_unit=_p(29.0, currency='USD', confidence=0.9),
        units_per_month_initial=_p(50.0, confidence=0.8),
        variable_cost_per_unit=_p(3.0, currency='USD'),
        growth_rate_monthly=_p(0.08, confidence=0.7),
    )],
    customer_dynamics=CustomerDynamics(
        monthly_churn_rate=_p(0.04, confidence=0.75),
        acquisition_cost_per_customer=_p(45.0, currency='USD', confidence=0.7),
    ),
)

print(f'Completeness before calc : {doc.completeness():.1%}')
print(f'schema_revision={doc.schema_revision}, input_revision={doc.input_revision}')

# %%
result_doc = calculate_subscription_recurring(
    doc,
    projection_months=24,
    monte_carlo_runs=500,
    random_seed=42,
)

sr = result_doc.computed.subscription_recurring
print(f'Status         : {sr.status.value}')
print(f'Warnings       : {sr.warnings or ["none"]}')
print(f'schema_revision: {result_doc.schema_revision}  (was {doc.schema_revision})')
print(f'Completeness   : {result_doc.completeness():.1%}')
print()

s = sr.summary

def _v(param, fmt='{:.0f}', suffix=''):
    if param.value is None:
        return param.status.value
    return fmt.format(param.value) + suffix

pd.DataFrame([
    ('Ending subscribers',   _v(s.ending_subscribers),              'subscribers'),
    ('Ending MRR',           _v(s.ending_mrr,            '${:,.0f}'), 'USD/month'),
    ('Ending cash',          _v(s.ending_cash,           '${:,.0f}'), 'USD'),
    ('Gross margin %',       _v(s.gross_margin_pct,      '{:.1%}'),    ''),
    ('LTV',                  _v(s.ltv,                   '${:,.0f}'), 'USD/subscriber'),
    ('LTV:CAC',              _v(s.ltv_to_cac_ratio,      '{:.1f}',  'x'), ''),
    ('CAC payback',          _v(s.cac_payback_months,    '{:.1f}',  ' mo'), ''),
    ('Break-even month',     _v(s.break_even_month),                 'month'),
    ('Runway months',        _v(s.runway_months,         '{:.1f}'),   'months'),
    ('Median burn multiple', _v(s.median_burn_multiple,  '{:.2f}'),   'ratio'),
], columns=['metric', 'value', 'unit'])

# %%
# Monthly projection — first 12 months
pd.DataFrame([
    {
        'mo':         r.month,
        'subs':       round(r.subscribers_end),
        'new_paid':   round(r.new_paid, 1),
        'organic':    round(r.new_organic, 1),
        'churned':    round(r.churned, 1),
        'mrr':        f'${r.mrr_end:,.0f}',
        'net_flow':   f'${r.net_cash_flow:,.0f}',
        'cash_bal':   f'${r.cash_balance:,.0f}',
    }
    for r in sr.monthly_rows[:12]
])

# %%
# Tornado — top inputs by impact on ending_cash
tornado_rows = [
    {
        'input': (
            r.input_path
            .replace('revenue_streams[0].', 'rs.')
            .replace('customer_dynamics.', 'cd.')
            .replace('core.', '')
        ),
        'base':  int(r.base_value)       if r.base_value is not None else None,
        'low':   int(r.low_metric_value) if r.low_metric_value is not None else None,
        'high':  int(r.high_metric_value) if r.high_metric_value is not None else None,
        'delta': int(r.delta_abs)        if r.delta_abs is not None else None,
        'range': r.range_source.value,
    }
    for r in sr.tornado
    if r.metric_name == 'ending_cash'
][:6]
print('Tornado — top inputs by |delta| on ending_cash:')
display(pd.DataFrame(tornado_rows))

# Monte Carlo
mc = sr.monte_carlo
print(f'\nMonte Carlo: {mc.runs} runs, seed={mc.random_seed}, horizon={sr.calculation_context.projection_months} mo')
print(f'  P(cash-out within horizon)   : {mc.probability_cashout_within_projection:.1%}')
print(f'  P(break-even before cash-out): {mc.probability_break_even_before_cashout:.1%}')
display(pd.DataFrame([
    {
        'metric': m.metric_name,
        'p05':    round(m.p05)  if m.p05  is not None else None,
        'p50':    round(m.p50)  if m.p50  is not None else None,
        'p95':    round(m.p95)  if m.p95  is not None else None,
        'mean':   round(m.mean) if m.mean is not None else None,
    }
    for m in mc.metrics
]))

# %% [markdown]
# ## 8. Графики
#
# Seaborn/matplotlib. Структура данных (DataFrame) та же — для переноса в другой рендерер достаточно заменить вызовы `sns.*` / `ax.*`.

# %%
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

sns.set_theme(style='whitegrid', palette='muted', font_scale=1.05)
C_BLUE, C_RED, C_GREEN = '#4878CF', '#D65F5F', '#56A23A'

monthly = pd.DataFrame([r.model_dump() for r in sr.monthly_rows])
be_mo     = s.break_even_month.value
runway_mo = s.runway_months.value
print(f'break-even: мес. {be_mo}  |  runway: {runway_mo:.1f} мес.')

# %%
# ── Рост подписчиков (декомпозиция) + Кэш-баланс ─────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Panel 1: bars = притоки/отток, line = итого
ax1b = ax1.twinx()
bw = 0.28
ax1b.bar(monthly['month'] - bw, monthly['new_paid'],    width=bw, alpha=0.4, color=C_BLUE,  label='Paid')
ax1b.bar(monthly['month'],      monthly['new_organic'], width=bw, alpha=0.4, color=C_GREEN, label='Organic')
ax1b.bar(monthly['month'] + bw, -monthly['churned'],   width=bw, alpha=0.35, color=C_RED,   label='Churn')
ax1b.axhline(0, color='black', linewidth=0.4)
ax1b.set_ylabel('подписчиков/мес', color='gray', fontsize=9)
ax1b.tick_params(colors='gray')

sns.lineplot(data=monthly, x='month', y='subscribers_end', ax=ax1,
             linewidth=2.5, color='black', label='Всего')
if be_mo:
    ax1.axvline(be_mo, color=C_GREEN, linestyle='--', linewidth=1.2,
                label=f'Break-even мес. {be_mo}')
ax1.set(title='Рост подписчиков', xlabel='Месяц', ylabel='Всего подписчиков')
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1b.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=8)

# Panel 2: cash balance с зонами
cash = monthly['cash_balance']
ax2.fill_between(monthly['month'], cash.clip(upper=0), 0, alpha=0.25, color=C_RED,   label='Ниже нуля')
ax2.fill_between(monthly['month'], cash.clip(lower=0), 0, alpha=0.15, color=C_GREEN, label='Выше нуля')
sns.lineplot(data=monthly, x='month', y='cash_balance', ax=ax2,
             linewidth=2.5, color=C_BLUE)
ax2.axhline(0, color=C_RED, linestyle='--', linewidth=0.8)
if runway_mo:
    ax2.axvline(runway_mo, color=C_RED, linestyle=':', linewidth=1.2,
                label=f'Runway {runway_mo:.1f} мес.')
ax2.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'${x:,.0f}'))
ax2.set(title='Кэш-баланс', xlabel='Месяц', ylabel='USD')
ax2.legend(fontsize=8)

plt.suptitle('Динамика роста и кэша', fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# %%
# ── Выручка vs Затраты + Чистый денежный поток ────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Panel 1
sns.lineplot(data=monthly, x='month', y='recognized_revenue', ax=ax1,
             linewidth=2, color=C_GREEN, label='Выручка')
sns.lineplot(data=monthly, x='month', y='total_cost', ax=ax1,
             linewidth=2, color=C_RED, label='Затраты')
ax1.fill_between(
    monthly['month'],
    monthly['recognized_revenue'], monthly['total_cost'],
    where=monthly['recognized_revenue'] >= monthly['total_cost'],
    alpha=0.12, color=C_GREEN, interpolate=True,
)
ax1.fill_between(
    monthly['month'],
    monthly['recognized_revenue'], monthly['total_cost'],
    where=monthly['recognized_revenue'] < monthly['total_cost'],
    alpha=0.12, color=C_RED, interpolate=True,
)
if be_mo:
    ax1.axvline(be_mo, color='gray', linestyle='--', linewidth=1, alpha=0.7,
                label=f'Break-even мес. {be_mo}')
ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'${x:,.0f}'))
ax1.set(title='Выручка vs Затраты', xlabel='Месяц', ylabel='USD/мес')
ax1.legend(fontsize=8)

# Panel 2: net cash flow bars colored by sign
colors = [C_GREEN if v >= 0 else C_RED for v in monthly['net_cash_flow']]
ax2.bar(monthly['month'], monthly['net_cash_flow'], color=colors, alpha=0.75)
ax2.axhline(0, color='black', linewidth=0.8)
ax2.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'${x:,.0f}'))
ax2.set(title='Чистый денежный поток', xlabel='Месяц', ylabel='USD/мес')

plt.suptitle('Экономика', fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# %%
# ── Tornado: влияние параметров на ending_cash ────────────────────────────
tc = pd.DataFrame([
    {
        'input': (
            r.input_path
            .replace('revenue_streams[0].', 'rs.')
            .replace('customer_dynamics.', 'cd.')
            .replace('core.', '')
        ),
        'low_delta':  (r.low_metric_value  - r.base_value)
                      if r.low_metric_value  is not None and r.base_value is not None else 0,
        'high_delta': (r.high_metric_value - r.base_value)
                      if r.high_metric_value is not None and r.base_value is not None else 0,
    }
    for r in sr.tornado
    if r.metric_name == 'ending_cash' and r.delta_abs is not None
][:8])

fig, ax = plt.subplots(figsize=(10, 5))
y = range(len(tc))
bh = 0.35
ax.barh([i + bh/2 for i in y], tc['high_delta'], height=bh,
        color=C_GREEN, alpha=0.75, label='Оптимистичный (+)')
ax.barh([i - bh/2 for i in y], tc['low_delta'],  height=bh,
        color=C_RED,   alpha=0.75, label='Пессимистичный (−)')
ax.set_yticks(list(y))
ax.set_yticklabels(tc['input'])
ax.axvline(0, color='black', linewidth=1)
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'${x:,.0f}'))
ax.set(
    title='Tornado: влияние параметров на ending_cash\n(дельта от базового кейса)',
    xlabel='Δ USD',
)
ax.legend()
plt.tight_layout()
plt.show()

# %%
# ── Monte Carlo: 4 субплота, каждый со своей шкалой ─────────────────────
mc_df = pd.DataFrame([
    {'metric': m.metric_name, 'p05': m.p05, 'p50': m.p50, 'p95': m.p95, 'mean': m.mean}
    for m in mc.metrics
    if m.p05 is not None
])

units = {
    'ending_cash':      'USD',
    'runway_months':    'мес.',
    'break_even_month': 'мес.',
    'ltv_to_cac_ratio': 'ratio',
}
fmt_usd = mtick.FuncFormatter(lambda x, _: f'${x:,.0f}')

fig, axes = plt.subplots(2, 2, figsize=(13, 7))
axes = axes.flatten()

for ax, (_, row) in zip(axes, mc_df.iterrows()):
    span = row['p95'] - row['p05']
    padding = span * 0.3 if span > 0 else 1
    ax.barh(0, span, left=row['p05'], height=0.5, alpha=0.3, color=C_BLUE)
    ax.scatter(row['p50'],  0, color=C_BLUE,      zorder=3, s=100, label='P50')
    ax.scatter(row['mean'], 0, color='darkorange', zorder=3, s=100, marker='D', label='Mean')
    ax.set_xlim(row['p05'] - padding, row['p95'] + padding)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_title(row['metric'], fontsize=11)
    ax.set_xlabel(units.get(row['metric'], ''))
    if row['metric'] == 'ending_cash':
        ax.xaxis.set_major_formatter(fmt_usd)
    # annotate P05 / P50 / P95
    for val, lbl in [(row['p05'], 'P05'), (row['p50'], 'P50'), (row['p95'], 'P95')]:
        ax.axvline(val, color='gray', linewidth=0.6, linestyle=':')
        ax.text(val, 0.35, lbl, ha='center', fontsize=8, color='gray')
    ax.legend(fontsize=8, loc='upper right')

plt.suptitle(
    f'Monte Carlo ({mc.runs} runs, seed={mc.random_seed}): P05 / P50 / P95 по метрикам',
    fontweight='bold',
)
plt.tight_layout()
plt.show()

