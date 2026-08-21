# ADR 0007: A grounded direct value satisfies a `component_sum` field — supersedes ADR-0005 §E for grounded sources

## Status

Accepted. Supersedes **ADR-0005 §E** (the calculator's "components required
regardless of source" gate). Realises the direction set by **ADR-0006 §D**
(Level-1 decomposition is opt-out; the empty-components "direct case" is a
first-class valid `Parameter` shape).

## Context

The Simple Subscription V1 calculator
(`calculators/subscription_recurring.py`) treated five fields as
*component-mandatory* aggregates: `revenue_streams[0].variable_cost_per_unit`,
`core.opex_salaries_monthly`, `core.opex_marketing_monthly`,
`core.opex_other_monthly`, `core.capex_initial`. The gate in
`_validate_parameter_quality` (ADR-0005 §E) blocked any of these whose
`components` list was empty and whose value was positive — **regardless of
provenance**:

```python
if requires_components and numeric_value > 0 and not parameter.components:
    errors.append(f"{path} is an unexplained aggregate and requires components.")
```

This conflated *"this field MAY be decomposed"* with *"this field MUST be
decomposed"*. A direct, grounded answer — the user states a monthly salary
cost of €1000, or the search subagent returns a single audit-clean total —
arrives as a `Parameter` with `value` set, `source = USER`/`WEB`,
`status = FOUND`, and `components = []`. That value is contract-valid:
`Parameter._formula_xor_components` (`contracts/parameters.py`) imposes **no**
components requirement; the block was pure calculator policy layered on top.

The observed failure: a grounded `core.opex_salaries_monthly = 1000 EUR`
(source USER) was rejected as an "unexplained aggregate". The planner read the
`BLOCKED` status, re-asked the user for a *component* (`founder_salary`), the
user re-stated the same total, no new component appeared, and the loop ran
until the per-field ask-user cap (`max_attempts_per_field = 3`) terminated the
turn still `BLOCKED`. A valid input produced a dead-end.

ADR-0006 §D had already declared decomposition opt-out and the empty-components
case first-class valid, and the recent fix `1d29b49` had flipped exactly one
field (`variable_cost_per_unit`) to `direct` as a per-field workaround. But the
calculator gate — the **sole producer of `BLOCKED`** — still enforced the stale
ADR-0005 §E rule for the remaining four fields. That gap, plus a field set
duplicated and already drifted across three layers (calculator literals,
profile `mode`, UI frozenset), is the root cause and the bug class.

## Decision

**The calculator never *forces* components to exist.** A grounded value with an
empty `components` list is accepted as a valid **direct total** for every field.
The `requires_components` plumbing (the per-field flag, the four inline literals,
and the force-block) is removed from `calculators/subscription_recurring.py`.

This is a single, field-agnostic **mechanism**, not the per-field
`mode = direct` flip of `1d29b49` repeated four more times. It subsumes that
fix's intent generally and covers the whole class at once.

### What still blocks (anti-masquerade intent, honestly scoped)

ADR-0005 §E's stated fear was a single web *sub-component* masquerading as a
whole aggregate. We **consciously narrow** that protection to non-grounded
values rather than dropping it:

- `source = DEFAULT` / `status = FALLBACK_DEFAULT` → still blocked ("uses a
  default value; explicit planner input is required").
- `source is None` (missing provenance) → still blocked ("missing source
  metadata").
- Missing `confidence`, missing `currency` (money fields), mixed currencies,
  missing required inputs → unchanged.

We do **not** preserve the §E protection for grounded `WEB`/`USER` totals: per
ADR-0006 §D a single grounded number is audit-clean, and second-guessing
grounded provenance is the search subagent's and planner's responsibility, not
the calculator's.

### What is *not* changed (deliberately scoped)

- **No new consistency check.** We do not add a calculator-side
  `value == sum(components)` validation. Planner-composed aggregates already set
  `value = sum(components)` upstream (`planner/acquisition.py`); a calculator
  re-sum would risk false blocks on FX-converted or optional-missing components
  — re-introducing the same bug class for a different reason.
- **Decomposition stays available and stays the centerpiece.** The profile
  keeps `mode = component_sum` for these paths, so the planner still
  *proactively proposes* line-item breakdowns (dev/design payroll, ads/agency
  tools, equipment/legal/fit-out) when a leaf is empty. Components, when
  present, still render as a breakdown and still feed the `has_components`
  provenance flag. Only the *coercion* is gone: a direct grounded total is no
  longer rejected for lacking a breakdown.
- **Planner, profile, and UI are untouched** by this change. Once the
  calculator returns `SUCCESS` for a grounded direct value, the planner's
  `BLOCKED`-replay path never fires and the ask-user cap is never reached — so
  the loop is fixed at the source without planner edits.

## Consequences

- The production loop is fixed for the whole class of formerly
  component-mandatory fields, generally — not per field.
- Component values never affect calculator math (they feed only the
  `has_components` provenance flag), so no KPI / tornado / Monte-Carlo output
  changes; existing decomposed documents calculate identically.
- **Follow-up (separate change): collapse the duplicated field set.** The
  "component_sum" set still lives in three places — the profile
  `field_acquisition.<path>.mode`, the UI `_REQUIRES_COMPONENTS` frozenset
  (`ui/calculator.py`, still listing `variable_cost_per_unit` after `1d29b49`),
  and (now removed) the calculator. Make the profile the single source of truth
  and derive the UI from it, so the drift that produced this bug cannot recur.
- **In-flight conversations** already stuck mid-loop cache `BLOCKED` status in
  the planner checkpointer; this code-only fix unblocks **new** conversations
  only. Existing stuck threads need `update_state` surgery, not retroactive
  recompute.
- `tests/test_subscription_recurring_calculator.py`: the canonical block test is
  inverted to an acceptance test (the exact production shape), a parametrized
  whole-class acceptance test locks the general mechanism, and a new test
  asserts a DEFAULT aggregate without components is still blocked (preserving the
  narrowed anti-masquerade coverage).
