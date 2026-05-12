# Subscription Recurring Calculator Specification

## Overview

This document specifies the first production implementation of the
`subscription_recurring` financial calculator for VentureScope.

The calculator turns a filled `BusinessDocument` into deterministic calculated
outputs for a subscription or recurring-revenue business. It also produces
bounded uncertainty analysis from the `Parameter` metadata already present in
the document.

The design is based on the prototype in:

- `notebooks/calculator/subscription_recurring_app.py`
- `notebooks/calculator/compass_artifact_wf-86750e8e-18bd-4fb5-a0cc-7b15468be03f_text_markdown.md`

The production calculator must be pure domain logic. It must not depend on
Streamlit, Pandas, Altair, SQLAlchemy, LangGraph, LLM clients, or application
runtime services.

## Goals

- Calculate a deterministic base-case subscription model from explicit input
  parameters.
- Refuse to calculate when required inputs are missing, invalid, defaulted, or
  insufficiently qualified by the planner/acquisition layer.
- Preserve provenance and confidence semantics by storing scalar calculated
  outputs as `Parameter[...]` claims.
- Store the bounded calculated result in `BusinessDocument.computed`, including
  monthly deterministic rows, summary metrics, tornado results, and Monte Carlo
  summary results.
- Keep Monte Carlo reproducible by requiring an explicit random seed.
- Use `Parameter.valid_range` and `Parameter.confidence` to derive uncertainty
  ranges.
- Return enough calculated output for a later critic module to assess model
  quality, suspicious outputs, and next clarification needs.

## Non-goals For V1

- Planner/acquisition implementation.
- Critic implementation.
- FX conversion.
- Annual billing, prepayments, discounts, and deferred revenue.
- Hiring plans or monthly OPEX schedules.
- CAC saturation or marketing efficiency curves.
- Pricing elasticity scenarios.
- Multiple revenue streams.
- Profile calculators other than `subscription_recurring`.
- Persisting raw Monte Carlo samples.

## Architecture

The implementation should use three layers:

```text
BusinessDocument
  -> subscription calculator
  -> ComputedMetrics.subscription_recurring
```

Recommended package shape:

```text
src/venturescope/calculators/
├── __init__.py
├── subscription_recurring.py
└── uncertainty.py
```

Contract models should remain in:

```text
src/venturescope/contracts/
```

If `computed.py` becomes too large, subscription-specific computed models may
move to a sibling file such as:

```text
src/venturescope/contracts/computed_subscription.py
```

Dependency direction:

```text
calculators -> contracts
contracts -/-> calculators
```

The calculator module may use the standard library and Pydantic contract models.
It should not use Pandas. UI and notebooks may convert typed rows into DataFrames
after calculation.

## BusinessDocument Boundary

`BusinessDocument` stores business facts, assumptions, profile selection, and
calculated outputs. It must not store conversation runtime state.

The subscription calculator writes calculated outputs to:

```text
BusinessDocument.computed.subscription_recurring
```

The critic result should not be stored under `computed`. Critic verdicts,
issues, and follow-up questions belong to conversation/workflow state or a
separate artifact because they describe review process, not calculated business
facts.

## Required Contract Changes

### ParameterStatus

Add explicit statuses for calculated output edge cases:

```python
class ParameterStatus(str, Enum):
    """Lifecycle state of a Parameter claim.

    MISSING: no usable value is available.
    FOUND: value was collected from a non-calculated source.
    FOUND_LOW_CONFIDENCE: value was collected but should be clarified.
    FALLBACK_DEFAULT: value came from a default and must be visible to the user.
    USER_ASKED: the system has asked the user for this value.
    CALCULATED: value was produced by deterministic calculation.
    UNAVAILABLE: value would normally be relevant but cannot be calculated.
    NOT_APPLICABLE: value does not apply to this business/profile/situation.
    """
```

`UNAVAILABLE` examples:

- LTV cannot be calculated because churn is zero.
- LTV:CAC cannot be calculated because CAC is not provided.

`NOT_APPLICABLE` examples:

- CAC payback is not applicable when there is no paid acquisition.

### ComputedMetrics Shape

Keep existing flat fields for compatibility:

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

Add a profile-specific typed section:

```text
computed.subscription_recurring
```

The profile-specific section should hold the full bounded calculated result for
the subscription calculator.

Scalar summary metrics inside the profile-specific section should be
`Parameter[...]` values with:

```text
source = CALCULATED
status = CALCULATED / UNAVAILABLE / NOT_APPLICABLE
confidence = inherited from relevant high-impact inputs
unit/currency = explicit
notes = explanation for unavailable or edge-case results
```

Monthly rows and compact analysis rows may use bare typed numbers because they
are structured calculation rows, not standalone claims.

## Calculator Request

The calculator must not use hidden defaults for calculation parameters.

It should accept explicit runtime settings:

```python
calculate_subscription_recurring(
    document: BusinessDocument,
    *,
    projection_months: int,
    monte_carlo_runs: int,
    random_seed: int,
) -> BusinessDocument
```

The exact return type may be either:

- a new `BusinessDocument` with `computed.subscription_recurring` populated, or
- a typed result object that can be applied to the document through the schema
  patch/updater layer.

The implementation should align with the project's patch/update architecture.
Modules should not mutate shared documents directly once patching is fully in
place.

Runtime settings:

- `projection_months` is the length of the deterministic projection table.
- `monte_carlo_runs` is the requested number of simulations.
- `random_seed` makes Monte Carlo reproducible.

Validation:

- `1 <= projection_months <= 60`
- `monte_carlo_runs` must be explicit.
- `random_seed` must be explicit.

Recommended orchestration policy, outside the calculator:

- interactive/UI calculations may request about 2,000 Monte Carlo runs;
- report/final calculations may request about 10,000 runs;
- tests may request 200-500 runs;
- UI/orchestrator may offer a lower run count if timing is too slow.

The calculator measures elapsed time but must not silently change the requested
run count.

## Input Contract

The calculator only supports one main subscription stream in V1:

```text
revenue_streams[0]
```

If additional `revenue_streams` are present, V1 must not merge them into the
subscription model. It should calculate only `revenue_streams[0]` and include a
warning that additional revenue streams are not included.

### Required Inputs

These inputs are required for a base-case calculation:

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

`core.capex_initial` must be explicitly filled, even when the value is zero:

```text
value = 0
source = USER or DOCUMENT
notes = "User confirmed no initial capex."
```

The calculator must not treat missing capex as zero.

All zero values that affect the result must be explicit user/document/integration
claims, not missing values interpreted as zero.

### Conditional Inputs

`customer_dynamics.acquisition_cost_per_customer` is required when:

- `core.opex_marketing_monthly.value > 0`, because paid acquisition is modeled
  as marketing spend divided by CAC; or
- LTV:CAC and CAC payback are expected to be calculated.

If CAC is missing and marketing spend is zero, the base subscription simulation
may still run, but CAC-related metrics should be `NOT_APPLICABLE` or
`UNAVAILABLE` with notes.

`core.effective_tax_rate` is optional:

- if provided, the model calculates after-tax cash flow;
- if missing, the model calculates pre-tax cash flow and records a warning.

No tax-rate default should be inserted by the calculator.

`core.target_runway_months` is optional:

- if provided, Monte Carlo calculates
  `probability_cashout_before_target`;
- if missing, that target-risk metric is not calculated.

The calculator may still calculate `probability_cashout_within_projection`.

If `target_runway_months > projection_months`, target-risk cannot be calculated
honestly. The request should fail validation or produce a blocking error.

## Planner Quality Assumptions

The planner/acquisition layer is responsible for collecting explainable inputs.
It must not pass numbers "from the ceiling" as if they were reliable facts.

The calculator is not a replacement for the planner, but it must defensively
block inputs that violate the quality contract.

Required/high-impact inputs must have:

- explicit `value`;
- non-default `status`;
- non-null `confidence`;
- source metadata;
- currency for money inputs;
- components/provenance when required by policy.

If a required/high-impact input uses `ParameterStatus.FALLBACK_DEFAULT`, the
calculator must block calculation. Defaults that materially affect the result
are not acceptable inputs for V1.

Low confidence is allowed if confidence is present. Low confidence should lower
output confidence and widen uncertainty ranges; it should not by itself block
the base-case calculation.

## Aggregate Component Policy

The planner should collect components for aggregate values. The calculator
should defensively block unexplained high-impact aggregates.

For `subscription_recurring` V1, these paths require explanation when value is
greater than zero:

```text
core.opex_salaries_monthly
core.opex_marketing_monthly
core.opex_other_monthly
core.capex_initial
```

The preferred future mechanism is profile field policy, for example:

```text
field_policy[path].requires_components = true
```

V1 may hard-code the subscription paths above until profile policies support
this directly.

Rule:

```text
if requires_components
and value > 0
and components are empty
and source is USER or DEFAULT
then block calculation with unexplained_aggregate
```

Reliable sources such as `DOCUMENT`, `WEB`, or future integration sources may be
accepted without components, but should still include `source_ref` when possible.

If `source_ref` is missing for a reliable source, calculation may proceed with a
warning.

`Parameter.value` remains the aggregate value consumed by the calculator.
Components explain/support that aggregate; they do not replace `value`.

## Currency Policy

V1 does not perform FX conversion.

All money inputs must have a currency, and all money inputs must use the same
currency.

If any required/high-impact money input is missing currency, calculation is
blocked.

If multiple currencies are present, calculation is blocked with a mixed-currency
error.

All computed money outputs use the single input currency.

TODO:

```text
Add FX conversion for mixed-currency inputs through an external rates API.
Store fx_rate_date and fx_rate_refs in CalculationContext when conversion is used.
```

## Input Interpretation

### Growth

`revenue_streams[0].growth_rate_monthly` is interpreted as gross organic
subscriber acquisition before churn.

Formula:

```text
new_organic = subscribers_start * growth_rate_monthly
```

It is not net growth after churn.

If the user says "we grow 5% per month", the planner must clarify whether that
means net growth after churn or gross organic growth before churn.

Validation:

```text
growth_rate_monthly >= 0
```

Negative gross organic acquisition is invalid in this model. Declining customer
base should be represented through churn/retention or a later explicit loss
driver.

### Churn And Retention

The calculator accepts churn directly or derives it from retention:

```text
if monthly_churn_rate is present:
    churn = monthly_churn_rate
elif monthly_retention_rate is present:
    churn = 1 - monthly_retention_rate
else:
    missing input
```

If both churn and retention are present, they must be consistent:

```text
monthly_churn_rate == 1 - monthly_retention_rate
```

Small floating-point tolerance is acceptable. A material conflict blocks
calculation.

### Marketing And CAC

`core.opex_marketing_monthly` is interpreted as paid acquisition budget in V1.
It is both:

- a cash expense; and
- a driver of new paid subscribers through CAC.

Formula:

```text
new_paid = opex_marketing_monthly / acquisition_cost_per_customer
```

This is appropriate only when the marketing number is performance/growth
acquisition spend with a direct CAC interpretation.

The planner should separate brand/PR/conference/content overhead into other
OPEX rather than passing it as paid acquisition marketing.

If `opex_marketing_monthly > 0`, CAC is required.

If `CAC = 0` and `opex_marketing_monthly > 0`, calculation is invalid.

If `CAC = 0` and `opex_marketing_monthly = 0`, paid acquisition is zero and
CAC-related ratios are not applicable.

### Cash Timing

V1 treats recognized subscription revenue as cash collected in the same month.

TODO:

```text
This is a simplification. V1 treats recognized subscription revenue as cash
collected in the same month. Annual prepayments, annual discounts, and deferred
revenue should be modeled separately.
```

### Taxes

If `effective_tax_rate` is provided, tax is applied only when monthly operating
profit is positive:

```text
tax = max(0, operating_profit) * effective_tax_rate
```

If `effective_tax_rate` is missing, the calculator uses pre-tax cash flow and
records a warning.

TODO:

```text
V1 does not model tax loss carryforwards or jurisdiction-specific tax rules.
```

### Salaries And OPEX Timing

V1 uses flat monthly OPEX components across the projection horizon:

```text
monthly_opex = salaries + rent_utilities + software_tools + marketing + other
```

TODO:

```text
Add hiring plans and monthly OPEX schedules in a later version.
```

## Hard Validation

Calculation must be blocked for:

- missing required inputs;
- required/high-impact inputs with missing confidence;
- required/high-impact inputs with `FALLBACK_DEFAULT`;
- required explained aggregates with missing components/provenance;
- missing currency on required money inputs;
- mixed currencies;
- `price_per_unit <= 0`;
- `units_per_month_initial < 0`;
- `variable_cost_per_unit < 0`;
- `monthly_churn_rate < 0` or `monthly_churn_rate > 1`;
- `monthly_retention_rate < 0` or `monthly_retention_rate > 1`;
- inconsistent churn and retention;
- `growth_rate_monthly < 0`;
- `acquisition_cost_per_customer < 0`;
- `acquisition_cost_per_customer = 0` when paid acquisition budget is greater
  than zero;
- any OPEX component less than zero;
- `founding_capital < 0`;
- `capex_initial < 0`;
- `effective_tax_rate < 0` or `effective_tax_rate > 1`;
- `projection_months < 1` or `projection_months > 60`;
- `target_runway_months > projection_months` when target-risk metrics are
  requested.

Warnings should be recorded, but calculation may continue, for:

- gross margin outside profile sanity range;
- churn outside profile sanity range while still between 0 and 1;
- LTV:CAC outside profile sanity range;
- very long CAC payback;
- break-even not reached inside projection horizon;
- cash does not run out inside projection horizon;
- tax rate missing, causing pre-tax calculation;
- reliable source without `source_ref`;
- additional revenue streams ignored by V1.

## Base-case Formulas

For each month:

```text
new_paid = marketing_budget / CAC
new_organic = subscribers_start * growth_rate_monthly
churned = subscribers_start * monthly_churn_rate
subscribers_end = max(0, subscribers_start - churned + new_paid + new_organic)
average_subscribers = (subscribers_start + subscribers_end) / 2
```

Revenue and MRR:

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

If gross margin is less than or equal to zero, the subscription simulation still
runs, but LTV, LTV:CAC, and CAC payback are unavailable or not applicable with
clear notes.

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

Runway is calculated by cash crossing, not by first-month burn.

If cash crosses below zero between two month-end balances:

```text
runway = completed_months_before_crossing
        + previous_positive_cash / monthly_cash_drop
```

Example:

```text
month 3 cash = 1,000
month 4 cash = -2,000
monthly cash drop = 3,000
runway = 3 + 1,000 / 3,000 = 3.33 months
```

If cash never goes below zero inside the projection horizon:

```text
runway_months.status = UNAVAILABLE
runway_months.notes = "Cash does not run out within the projection horizon."
```

The projection should still include ending cash and cashout probability metrics.

Burn multiple:

```text
net_burn = max(0, -net_cash_flow)
net_new_arr = (mrr_end - previous_mrr_end) * 12
burn_multiple = net_burn / net_new_arr
```

If `net_new_arr <= 0`, burn multiple is unavailable for that row.

## Computed Output Contract

The `subscription_recurring` computed section should include:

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

The exact field names can be refined during implementation, but the semantic
sections should remain.

### Calculation Context

Use and extend `CalculationContext` as needed:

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

Timing metadata should record elapsed milliseconds for:

```text
base_case_elapsed_ms
tornado_elapsed_ms
monte_carlo_elapsed_ms
total_elapsed_ms
```

The calculator records timing. UI/orchestrator decides whether to offer fewer
Monte Carlo runs.

### Inputs Used

The calculator should record the normalized inputs it consumed:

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

This lets later critic/report code reason about input quality and output
reliability without reconstructing what the calculator used.

### Summary Metrics

Store scalar summary metrics as `Parameter[...]`:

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

Money metrics should use the shared input currency.

Confidence should be inherited as described in "Computed Confidence".

### Monthly Rows

Store the deterministic base-case monthly table in `computed` as bounded rows.

Hard limit:

```text
projection_months <= 60
```

Recommended row fields:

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

Monthly row fields may be bare typed numbers.

### Compatibility Fields

For compatibility, also populate existing flat `ComputedMetrics` fields where
possible:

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

Note: despite the legacy name `monthly_net_cash_projection`, existing code has
used this as cash balance projection. If the field is repurposed later, migrate
carefully.

## Computed Confidence

Scalar computed metrics inherit confidence from relevant high-impact inputs.

V1 rule:

```text
computed confidence = minimum confidence among relevant high-impact inputs
```

Reason:

- the output should not be more reliable than its weakest important input;
- the rule is conservative and easy for critic/planner to explain;
- weak drivers are visible for follow-up clarification.

Examples:

```text
runway_months depends on revenue, churn, CAC, OPEX, capital, capex
weakest relevant input confidence = 0.45
runway_months.confidence = 0.45
```

Computed metrics may also include notes naming low-confidence drivers.

If a required/high-impact input is missing confidence, calculation is blocked
before output confidence is calculated.

## Uncertainty Policy

Uncertainty range derivation should be explicit and centralized. Recommended
location:

```text
src/venturescope/contracts/uncertainty.py
```

or, if contracts should not yet own it:

```text
src/venturescope/calculators/uncertainty.py
```

Preferred V1 policy:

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

Represent explicitly, for example:

```python
CONFIDENCE_RELATIVE_RANGE_POLICY = (
    ConfidenceRange(min_confidence=0.8, relative_delta=0.10),
    ConfidenceRange(min_confidence=0.6, relative_delta=0.25),
    ConfidenceRange(min_confidence=0.4, relative_delta=0.50),
    ConfidenceRange(min_confidence=0.0, relative_delta=1.00),
)
```

Bounds:

- rate fields such as churn and tax must remain within `0..1`;
- growth must remain `>= 0`;
- money and count fields must remain `>= 0`.

The range source should be recorded:

```text
valid_range
confidence_policy
unavailable
```

Base-case calculation always uses `Parameter.value`; uncertainty ranges are only
for tornado and Monte Carlo.

## Tornado Analysis

Tornado answers:

```text
Which uncertain inputs most affect the result?
```

V1 should run tornado for high-impact parameters with available uncertainty
ranges.

For each parameter:

1. Run base-case.
2. Override one parameter with low value.
3. Override the same parameter with high value.
4. Record impact on ending cash, runway, and break-even month.

Recommended saved row fields:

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

Tornado result should be stored in `BusinessDocument.computed.subscription_recurring`
because it is compact and useful for critic/reporting.

## Monte Carlo Analysis

Monte Carlo answers:

```text
How risky is the projection overall when uncertain inputs move together?
```

V1 uses triangular distributions derived from low/base/high ranges.

Distribution policy:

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

The triangular distribution is preferred for V1 because it is easy to explain:

```text
low / most likely / high
```

Future versions may use lognormal or other asymmetric distributions for CAC and
other naturally skewed variables.

Monte Carlo must be reproducible:

```text
same inputs + same random_seed + same runs -> same summary
```

Do not store raw simulation samples. Store only summary results.

Recommended saved summary:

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

If `target_runway_months` is missing:

```text
probability_cashout_before_target = None
warning = "Target runway was not provided, so cash-out-before-target risk was not calculated."
```

Still calculate:

```text
probability_cashout_within_projection
```

## Critic Boundary

The critic runs after the calculator.

The critic should not re-implement deterministic formulas line by line. It can
trust calculator formulas as domain code.

The critic should review:

- whether high-impact inputs are sufficiently supported;
- whether low-confidence parameters drive important outputs;
- whether profile sanity ranges are violated;
- whether outputs look suspicious relative to inputs;
- whether break-even occurs after cashout or other summary narratives conflict;
- whether burn multiple, LTV:CAC, or runway conclusions are too optimistic;
- which parameters planner should clarify next.

The critic needs access to:

- inputs used;
- validation warnings/errors;
- base-case summary;
- monthly rows;
- tornado result;
- Monte Carlo summary;
- calculation context and timing.

Critic output should belong to conversation/workflow state or a report artifact,
not to `BusinessDocument.computed`.

## Future Versions

### V2

- Annual billing and prepaid cash-flow timing.
- Annual discount.
- Deferred revenue.
- Hiring plan and monthly OPEX schedule.
- FX conversion through rates API.
- Critic implementation.
- Planner quality gates for components and confidence.

### V3

- CAC saturation / marketing efficiency curve.
- Pricing elasticity scenarios.
- Richer Monte Carlo distributions beyond triangular.
- Multiple revenue streams.
- Additional profile-specific calculators such as marketplace, project contract,
  transactional retail, and unit production.

## First Implementation Slice

Recommended first implementation:

1. Contracts:
   - add `ParameterStatus.UNAVAILABLE`;
   - add `ParameterStatus.NOT_APPLICABLE`;
   - document every `ParameterStatus` value;
   - add subscription-specific computed models;
   - add explicit uncertainty policy.

2. Calculator:
   - pure `subscription_recurring` calculator without Pandas or Streamlit;
   - input extraction and validation;
   - deterministic monthly rows;
   - summary metrics as `Parameter[...]`;
   - confidence inheritance;
   - tornado by `valid_range` / confidence-derived range;
   - Monte Carlo triangular summary with explicit seed and runs;
   - timing metadata.

3. Tests:
   - blocks missing required inputs;
   - blocks fallback defaults for high-impact inputs;
   - blocks missing confidence for required/high-impact inputs;
   - blocks mixed currencies;
   - blocks missing currency;
   - blocks missing components for explained aggregates;
   - calculates a known base-case;
   - derives churn from retention;
   - detects churn/retention conflict;
   - handles churn `0` by making LTV unavailable;
   - handles negative gross margin by making unit economics unavailable;
   - calculates runway crossing interpolation;
   - populates monthly rows and compatibility fields;
   - computes output confidence as minimum relevant input confidence;
   - derives confidence ranges from the explicit policy;
   - produces reproducible Monte Carlo summaries with the same seed.
