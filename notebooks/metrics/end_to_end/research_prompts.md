# Research prompts — `expected_ranges` для researched полей

**15 промптов = 5 кейсов × 3 RESEARCHED поля** (`monthly_churn_rate`,
`acquisition_cost_per_customer`, `core.opex_salaries_monthly`).

Stated поля (`price_per_unit`, `units_per_month_initial`) — захардкожены
в `eval_cases.py.stated_facts`, не исследуются. См. [README.md] §Pivot.

**Workflow:**
1. Открой search-grounded LLM (ChatGPT с web search / Perplexity).
2. Один кейс = одна сессия (контекст идеи кэшируется).
3. Копируешь промпт целиком — получаешь JSON.
4. Внизу каждого кейса — paste-back snippet под `expected_ranges`.

**Качество эталонов важнее скорости.** Промпт требует TIGHT range
(max-low/min-high ≤ 3x). Если LLM возвращает диапазон шире — переспроси
с явным «narrow it for THIS specific case». Без URL источника диапазон
в репо не идёт.

---

## Case `sub-01` — B2B HR analytics SaaS for tech companies, $99/seat/month.

- **location:** San Francisco, USA
- **currency:** USD
- **research context:** B2B SaaS sold to HR teams at US tech companies (200-1000 employees). Initial team: 2 cofounders (CEO+CTO) + 1 senior engineer in San Francisco. Founding capital $750k seed. Marketing budget $15k/month.

### `sub-01` × `customer_dynamics.monthly_churn_rate` (1/3)
_monthly customer churn rate (paying-customer cancellations / month)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2B HR analytics SaaS for tech companies, $99/seat/month.
- location: San Francisco, USA
- reporting_currency: USD
- target_field: customer_dynamics.monthly_churn_rate
- field_human_name: monthly customer churn rate (paying-customer cancellations / month)
- relevant_context: B2B SaaS sold to HR teams at US tech companies (200-1000 employees). Initial team: 2 cofounders (CEO+CTO) + 1 senior engineer in San Francisco. Founding capital $750k seed. Marketing budget $15k/month.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in USD.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-01` × `customer_dynamics.acquisition_cost_per_customer` (2/3)
_blended customer acquisition cost per paying customer_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2B HR analytics SaaS for tech companies, $99/seat/month.
- location: San Francisco, USA
- reporting_currency: USD
- target_field: customer_dynamics.acquisition_cost_per_customer
- field_human_name: blended customer acquisition cost per paying customer
- relevant_context: B2B SaaS sold to HR teams at US tech companies (200-1000 employees). Initial team: 2 cofounders (CEO+CTO) + 1 senior engineer in San Francisco. Founding capital $750k seed. Marketing budget $15k/month.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in USD.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-01` × `core.opex_salaries_monthly` (3/3)
_monthly total salaries cost (gross, employer-side, all initial team)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2B HR analytics SaaS for tech companies, $99/seat/month.
- location: San Francisco, USA
- reporting_currency: USD
- target_field: core.opex_salaries_monthly
- field_human_name: monthly total salaries cost (gross, employer-side, all initial team)
- relevant_context: B2B SaaS sold to HR teams at US tech companies (200-1000 employees). Initial team: 2 cofounders (CEO+CTO) + 1 senior engineer in San Francisco. Founding capital $750k seed. Marketing budget $15k/month.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in USD.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

#### Paste-back template

Когда соберёшь все 3 JSON-ответа — впечатай в `eval_cases.py`
в поле `expected_ranges` кейса `sub-01`:

```python
expected_ranges={
    "customer_dynamics.monthly_churn_rate": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "core.opex_salaries_monthly": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
},
```

---

## Case `sub-02` — B2C language-learning mobile app for working professionals in Berlin, €9/month.

- **location:** Berlin, Germany
- **currency:** EUR
- **research context:** B2C language-learning mobile subscription app, €9/mo single tier. Target: Berlin working professionals 25-45. Team: 1 founder + 1 mobile dev in Berlin. Founding capital €200k F&F. Marketing €8k/mo paid social.

### `sub-02` × `customer_dynamics.monthly_churn_rate` (1/3)
_monthly customer churn rate (paying-customer cancellations / month)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2C language-learning mobile app for working professionals in Berlin, €9/month.
- location: Berlin, Germany
- reporting_currency: EUR
- target_field: customer_dynamics.monthly_churn_rate
- field_human_name: monthly customer churn rate (paying-customer cancellations / month)
- relevant_context: B2C language-learning mobile subscription app, €9/mo single tier. Target: Berlin working professionals 25-45. Team: 1 founder + 1 mobile dev in Berlin. Founding capital €200k F&F. Marketing €8k/mo paid social.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in EUR.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-02` × `customer_dynamics.acquisition_cost_per_customer` (2/3)
_blended customer acquisition cost per paying customer_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2C language-learning mobile app for working professionals in Berlin, €9/month.
- location: Berlin, Germany
- reporting_currency: EUR
- target_field: customer_dynamics.acquisition_cost_per_customer
- field_human_name: blended customer acquisition cost per paying customer
- relevant_context: B2C language-learning mobile subscription app, €9/mo single tier. Target: Berlin working professionals 25-45. Team: 1 founder + 1 mobile dev in Berlin. Founding capital €200k F&F. Marketing €8k/mo paid social.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in EUR.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-02` × `core.opex_salaries_monthly` (3/3)
_monthly total salaries cost (gross, employer-side, all initial team)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2C language-learning mobile app for working professionals in Berlin, €9/month.
- location: Berlin, Germany
- reporting_currency: EUR
- target_field: core.opex_salaries_monthly
- field_human_name: monthly total salaries cost (gross, employer-side, all initial team)
- relevant_context: B2C language-learning mobile subscription app, €9/mo single tier. Target: Berlin working professionals 25-45. Team: 1 founder + 1 mobile dev in Berlin. Founding capital €200k F&F. Marketing €8k/mo paid social.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in EUR.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

#### Paste-back template

Когда соберёшь все 3 JSON-ответа — впечатай в `eval_cases.py`
в поле `expected_ranges` кейса `sub-02`:

```python
expected_ranges={
    "customer_dynamics.monthly_churn_rate": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "core.opex_salaries_monthly": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
},
```

---

## Case `sub-03` — B2B regulatory reporting SaaS for small/mid EU asset managers, €499/month per firm.

- **location:** Amsterdam, Netherlands
- **currency:** EUR
- **research context:** B2B regulatory-reporting SaaS for small/mid EU asset managers (AUM <€2B, NL/DE), €499/mo flat per firm. Team: 2 ex-compliance cofounders + 1 backend eng in Amsterdam. Founding capital €500k angel. Long sales cycle (~3 mo).

### `sub-03` × `customer_dynamics.monthly_churn_rate` (1/3)
_monthly customer churn rate (paying-customer cancellations / month)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2B regulatory reporting SaaS for small/mid EU asset managers, €499/month per firm.
- location: Amsterdam, Netherlands
- reporting_currency: EUR
- target_field: customer_dynamics.monthly_churn_rate
- field_human_name: monthly customer churn rate (paying-customer cancellations / month)
- relevant_context: B2B regulatory-reporting SaaS for small/mid EU asset managers (AUM <€2B, NL/DE), €499/mo flat per firm. Team: 2 ex-compliance cofounders + 1 backend eng in Amsterdam. Founding capital €500k angel. Long sales cycle (~3 mo).

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in EUR.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-03` × `customer_dynamics.acquisition_cost_per_customer` (2/3)
_blended customer acquisition cost per paying customer_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2B regulatory reporting SaaS for small/mid EU asset managers, €499/month per firm.
- location: Amsterdam, Netherlands
- reporting_currency: EUR
- target_field: customer_dynamics.acquisition_cost_per_customer
- field_human_name: blended customer acquisition cost per paying customer
- relevant_context: B2B regulatory-reporting SaaS for small/mid EU asset managers (AUM <€2B, NL/DE), €499/mo flat per firm. Team: 2 ex-compliance cofounders + 1 backend eng in Amsterdam. Founding capital €500k angel. Long sales cycle (~3 mo).

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in EUR.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-03` × `core.opex_salaries_monthly` (3/3)
_monthly total salaries cost (gross, employer-side, all initial team)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2B regulatory reporting SaaS for small/mid EU asset managers, €499/month per firm.
- location: Amsterdam, Netherlands
- reporting_currency: EUR
- target_field: core.opex_salaries_monthly
- field_human_name: monthly total salaries cost (gross, employer-side, all initial team)
- relevant_context: B2B regulatory-reporting SaaS for small/mid EU asset managers (AUM <€2B, NL/DE), €499/mo flat per firm. Team: 2 ex-compliance cofounders + 1 backend eng in Amsterdam. Founding capital €500k angel. Long sales cycle (~3 mo).

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in EUR.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

#### Paste-back template

Когда соберёшь все 3 JSON-ответа — впечатай в `eval_cases.py`
в поле `expected_ranges` кейса `sub-03`:

```python
expected_ranges={
    "customer_dynamics.monthly_churn_rate": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "core.opex_salaries_monthly": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
},
```

---

## Case `sub-04` — B2C premium fitness coaching subscription delivered via mobile app, $49/month, US.

- **location:** Austin, USA
- **currency:** USD
- **research context:** B2C premium fitness-coaching mobile subscription, $49/mo, US. Target: women 30-50 into functional fitness. Founder has 3000 Instagram followers as warm audience. Team: 1 founder coach + 1 part-time content editor in Austin. Founding capital $100k. Marketing $4k/mo Instagram + influencer.

### `sub-04` × `customer_dynamics.monthly_churn_rate` (1/3)
_monthly customer churn rate (paying-customer cancellations / month)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2C premium fitness coaching subscription delivered via mobile app, $49/month, US.
- location: Austin, USA
- reporting_currency: USD
- target_field: customer_dynamics.monthly_churn_rate
- field_human_name: monthly customer churn rate (paying-customer cancellations / month)
- relevant_context: B2C premium fitness-coaching mobile subscription, $49/mo, US. Target: women 30-50 into functional fitness. Founder has 3000 Instagram followers as warm audience. Team: 1 founder coach + 1 part-time content editor in Austin. Founding capital $100k. Marketing $4k/mo Instagram + influencer.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in USD.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-04` × `customer_dynamics.acquisition_cost_per_customer` (2/3)
_blended customer acquisition cost per paying customer_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2C premium fitness coaching subscription delivered via mobile app, $49/month, US.
- location: Austin, USA
- reporting_currency: USD
- target_field: customer_dynamics.acquisition_cost_per_customer
- field_human_name: blended customer acquisition cost per paying customer
- relevant_context: B2C premium fitness-coaching mobile subscription, $49/mo, US. Target: women 30-50 into functional fitness. Founder has 3000 Instagram followers as warm audience. Team: 1 founder coach + 1 part-time content editor in Austin. Founding capital $100k. Marketing $4k/mo Instagram + influencer.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in USD.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-04` × `core.opex_salaries_monthly` (3/3)
_monthly total salaries cost (gross, employer-side, all initial team)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2C premium fitness coaching subscription delivered via mobile app, $49/month, US.
- location: Austin, USA
- reporting_currency: USD
- target_field: core.opex_salaries_monthly
- field_human_name: monthly total salaries cost (gross, employer-side, all initial team)
- relevant_context: B2C premium fitness-coaching mobile subscription, $49/mo, US. Target: women 30-50 into functional fitness. Founder has 3000 Instagram followers as warm audience. Team: 1 founder coach + 1 part-time content editor in Austin. Founding capital $100k. Marketing $4k/mo Instagram + influencer.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in USD.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

#### Paste-back template

Когда соберёшь все 3 JSON-ответа — впечатай в `eval_cases.py`
в поле `expected_ranges` кейса `sub-04`:

```python
expected_ranges={
    "customer_dynamics.monthly_churn_rate": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "core.opex_salaries_monthly": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
},
```

---

## Case `sub-05` — B2B construction project-management SaaS for UK SME contractors, £79/seat/month.

- **location:** Manchester, United Kingdom
- **currency:** GBP
- **research context:** B2B construction project-management SaaS for UK SME contractors (£5-50M revenue, 20-200 employees), £79/seat/mo. Team: 3 cofounders ex-construction + 2 engineers in Manchester. Founding capital £400k seed. Marketing £6k/mo trade press + LinkedIn.

### `sub-05` × `customer_dynamics.monthly_churn_rate` (1/3)
_monthly customer churn rate (paying-customer cancellations / month)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2B construction project-management SaaS for UK SME contractors, £79/seat/month.
- location: Manchester, United Kingdom
- reporting_currency: GBP
- target_field: customer_dynamics.monthly_churn_rate
- field_human_name: monthly customer churn rate (paying-customer cancellations / month)
- relevant_context: B2B construction project-management SaaS for UK SME contractors (£5-50M revenue, 20-200 employees), £79/seat/mo. Team: 3 cofounders ex-construction + 2 engineers in Manchester. Founding capital £400k seed. Marketing £6k/mo trade press + LinkedIn.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in GBP.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-05` × `customer_dynamics.acquisition_cost_per_customer` (2/3)
_blended customer acquisition cost per paying customer_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2B construction project-management SaaS for UK SME contractors, £79/seat/month.
- location: Manchester, United Kingdom
- reporting_currency: GBP
- target_field: customer_dynamics.acquisition_cost_per_customer
- field_human_name: blended customer acquisition cost per paying customer
- relevant_context: B2B construction project-management SaaS for UK SME contractors (£5-50M revenue, 20-200 employees), £79/seat/mo. Team: 3 cofounders ex-construction + 2 engineers in Manchester. Founding capital £400k seed. Marketing £6k/mo trade press + LinkedIn.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in GBP.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

### `sub-05` × `core.opex_salaries_monthly` (3/3)
_monthly total salaries cost (gross, employer-side, all initial team)_

````
You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: B2B construction project-management SaaS for UK SME contractors, £79/seat/month.
- location: Manchester, United Kingdom
- reporting_currency: GBP
- target_field: core.opex_salaries_monthly
- field_human_name: monthly total salaries cost (gross, employer-side, all initial team)
- relevant_context: B2B construction project-management SaaS for UK SME contractors (£5-50M revenue, 20-200 employees), £79/seat/mo. Team: 3 cofounders ex-construction + 2 engineers in Manchester. Founding capital £400k seed. Marketing £6k/mo trade press + LinkedIn.

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in GBP.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
````

#### Paste-back template

Когда соберёшь все 3 JSON-ответа — впечатай в `eval_cases.py`
в поле `expected_ranges` кейса `sub-05`:

```python
expected_ranges={
    "customer_dynamics.monthly_churn_rate": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
    "core.opex_salaries_monthly": ResearchRange(
        metric_definition="<from JSON>",
        preferred_range_low=<from JSON>,
        preferred_range_high=<from JSON>,
        unit="<from JSON>",
        source_url="<from JSON>",
        supporting_urls=[<from JSON>],
        notes="<from JSON>",
    ),
},
```

---
