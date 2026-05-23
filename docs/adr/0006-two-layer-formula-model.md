# ADR 0006: Two-layer formula model — Level-1 SUM components × Level-2 formula on `AtomicParameter`

## Status

Proposed

## Context

The planner builds a `BusinessDocument` field-by-field. Two LLM-driven mechanisms can produce a single number that ends up on a `Parameter`:

1. **Planner-level decomposition** (`planner/decompose.py` + `planner/acquisition.py:_compose_payload_if_ready`). The LLM proposes 1–3 named components ahead of time; the planner collects each component value separately (web search or user question); the composer sums them. Structure persists in `Parameter.components + aggregation`, rendered by `ui/calculator.py:_formula_from_parameter` + `_render_formula_block` as a "breakdown" block.

2. **Search-agent compute** (`search/agent.py` + `search/compute.py:evaluate_formula`). Inside one search-agent invocation, the LLM may call the `compute` tool with a free arithmetic formula (`+ - * / ()` via `simpleeval`) and a `variables` dict. The runtime enforces that every variable was returned by a prior `search_sub_metric` call (grounded). The agent then calls `finish` with a single number.

After ADR-0003 (static source preference) and the refactor that dropped `percent_of_reference_plus_sum` and `weighted_average` (commit `c3dfe1b`), the planner-level mechanism is reduced to `direct | component_sum`. This exposed two structural issues:

- **The two mechanisms are not parallel — they are nested.** A planner-level component (e.g. `salary_payroll` inside `core.opex_salaries_monthly`) may itself be computed by the search-agent through `compute` (`gross_salary * (1 + payroll_tax / 100)`). Today the inner formula is **discarded**: only the final number and a free-text `note` survive on the `AtomicParameter`.

- **Level-1 decomposition is unconditionally invoked for every field declared `component_sum`.** The LLM is forced to invent 2–3 components even when the field has no meaningful business breakdown. Recently observed: `revenue_streams[0].variable_cost_per_unit` got `[app_store_fees_per_subscription=15%, payment_processing_per_web_purchase=5%, usage_based_backend_cost_per_active_user=0 EUR/month]` for a web-only product that has no App Store. The aggregate displayed `15 + 5 + 0 = 20 EUR/subscriber/month` — units mixed, fabricated components, no grounding.

The user expressed the target mental model as: *"decomposition is a tool to clarify a number when direct web-search is unreliable but sub-parts are reliably searchable, not 'always break into 3 pieces'"*. Two real examples:

- **Office rent** — direct search "monthly rent for an office in Berlin" returns garbage; `area_sqm * price_per_sqm` is reliable from per-component benchmarks.
- **Fully-loaded salary** — search returns gross salary; `gross * (1 + tax_rate)` is the right composition.

Both fit the **search-agent compute** mechanism naturally; neither fits the **planner-level decomposition** mechanism, because neither is a sum of disjoint business categories.

CAPEX, OPEX-salaries, OPEX-marketing remain genuine SUM cases (equipment + legal + fit-out; dev_payroll + ops_payroll; ads + agency + tools). The two mechanisms must coexist, but with a clear, durable contract.

## Decision

Adopt a **two-layer formula model** with the following invariants.

### A. Two layers, nested

| Layer | Owner | Operation | Storage |
|---|---|---|---|
| **Level 1** | `planner/decompose.py` + `planner/acquisition.py` | SUM of unit-consistent components | `Parameter.components: list[ParameterComponent]` + `aggregation: SUM` |
| **Level 2** | `search/agent.py` + `search/compute.py` | Free arithmetic `+ - * / ()` over grounded variables | `AtomicParameter.formula: Formula \| None` (new field) |

Level 2 may appear **inside** a Level-1 component (`ParameterComponent.value: AtomicParameter[float]`) or directly on a `Parameter` whose Level-1 decomposition is empty (the `direct` case). It never replaces Level 1; the two are orthogonal axes of "how the number was assembled".

### B. Reuse the existing `Formula` shape

`ui/calculator.py` already defines `Formula(expression: str, components: tuple[FormulaComponent, ...])` as a frozen dataclass for rendering Level-1 breakdowns. Promote it into `contracts/parameters.py` as a Pydantic model and reuse it for Level-2 storage. Do not invent parallel types (`ComponentDerivation`, `FormulaVariable`, etc.).

Extend `FormulaComponent` with provenance fields needed at storage time:

```python
class FormulaComponent(BaseModel):
    label: str
    value: float | None = None
    unit: str | None = None
    source_url: str | None = None              # back-compat for existing UI
    source_refs: list[str] = []                # new — full URL list
    confidence: ConfidenceLabel | None = None  # new
    note: str | None = None                    # new

class Formula(BaseModel):
    expression: str
    components: list[FormulaComponent] = []
```

### C. `formula` lives on `AtomicParameter`, not on `Parameter` or `ParameterComponent`

Both `Parameter` (direct-field case) and `ParameterComponent.value` (Level-1 component case) are `AtomicParameter[T]`. Putting `formula` on the base means a single declaration covers both, and no duplication.

A `Parameter` (aggregate with `components + aggregation`) MUST NOT carry its own `formula` — that would be two contradictory derivations on the same number. Enforced by a Pydantic `model_validator(mode="after")` on `Parameter`: raise `ValueError` if both `formula` and (`components` or `aggregation`) are populated.

### D. Level-1 decomposition becomes opt-out

`planner/decompose.py:_DecompositionPlan.components` relaxes from `min_length=2` to `min_length=0`. The system prompt tells the LLM:

- *Return an empty list if direct web-search is reliable for this field in this location/industry, or if decomposition does not improve the estimate.*
- *All components MUST be in the same unit as the aggregate (`output_unit`). Do not mix percentages with absolute amounts. If you would naturally express a component as "X% of Y", that belongs inside the Level-2 formula of a single component, not as a separate Level-1 component.*

An empty list propagates through `build_dynamic_recipes` (already skips empty specs); the field then behaves as `direct` and is passed to the search-agent as a whole, where Level 2 may still produce a formula.

### E. Search agent surfaces formula+variables explicitly

`search/agent.py:finish` tool schema gains two optional fields:

```python
"formula":   {"type": ["string", "null"]},
"variables": {"type": ["array",  "null"], "items": FormulaVariable schema},
```

When the agent calls `compute` and then `finish`, it must populate both. The values mirror what was passed to `compute` (and validated for grounding by `_execute_compute`). When `compute` was not used (single-search atomic answer), both stay `null`.

`FieldEvidence` (`planner/schema.py`) gains the same two fields; `acquisition._component_payload` and the direct-field write path in `planner/schema_adapter.py` materialize them into `AtomicParameter.formula`.

## Consequences

### Enables

- **The UI breakdown becomes truthful end-to-end.** Both Level-1 (aggregate SUM) and Level-2 (per-component or per-direct-field formula) render through the same `_render_formula_block`, with per-variable provenance (each variable in a formula gets its source URL/refs/confidence). The "office rent = area × price/m²" and "salary_loaded = gross × (1 + tax)" cases become visible breakdowns rather than opaque single numbers.
- **Decomposition stops fabricating.** With `min_length=0` and the unit-consistency rule, the LLM either proposes a meaningful unit-consistent breakdown or declines. Fields like `variable_cost_per_unit` for products with no real business sub-categorization fall through to the search-agent, which produces a Level-2 formula or a single grounded number — both audit-clean.
- **Single source of truth for formula shape.** Promoting `Formula` to `contracts/` removes duplication; the UI renderer becomes a thin projection over a contract type.

### Costs

- **One new persistent field on the base contract.** `AtomicParameter.formula` shows up on every atomic value in every snapshot. Defaults to `None`, but cannot be removed once written without a data migration.
- **Validator strictness.** A `Parameter` mistakenly given both `formula` and `components+aggregation` now raises at validation time, not silently. This will surface any latent code path that tries to write both — pay this cost during the rollout.
- **Search-agent contract widens.** `finish` accepts two more optional fields, and the agent prompt must remind the LLM to fill them when `compute` was used. One more reason to inspect production logs for missing-formula cases.

### Migration

- Snapshots written before this ADR have no `formula` key on any `AtomicParameter`; Pydantic fills `None` on load. Backwards compatible.
- `Parameter` validator is new but matches an invariant that the planner has always satisfied implicitly (we have never written `formula` before). No legacy violation possible.
- The pre-existing red snapshot tests in `tests/planner/test_parity_snapshots.py` (red before commit `c3dfe1b`) remain red for unrelated reasons; the rollout must not be conflated with those.
- No checkpointer migration needed — `PlannerState` and `FieldEvidence` get new optional fields; existing rows deserialize with defaults.

### Rejected alternatives

- **DSL / expression-tree on `Parameter`.** Considered an arbitrary expression model with named references between parameters. Rejected as scope-explosion: cycle detection, dependency-aware recomputation, UI editing of expressions. The current need is exhausted by `simpleeval` strings stored as `Formula.expression` with already-resolved variable values.
- **Recursive `ParameterComponent.components`.** Considered allowing components to nest indefinitely. Rejected as unnecessary — every observed case fits exactly two levels (aggregate SUM × inner formula). Recursion would force every consumer of `Parameter` to handle arbitrary depth.
- **Invent new `ComponentDerivation` / `FormulaVariable` types.** Considered as a parallel shape distinct from the UI's `Formula`. Rejected after grep showed `ui/calculator.py` already had the right shape. Two types for the same concept would have drifted apart.
- **Store formula only on `ParameterComponent`, not on `AtomicParameter`.** Direct fields (`rent` with no Level-1 decomposition) would have no place for their Level-2 formula — inconsistent. Putting `formula` on the base type (`AtomicParameter`) is the symmetric choice.
- **Parse formula+variables out of the search-agent's tool-call log.** Considered to avoid widening `finish`. Rejected as fragile: multiple `compute` calls, mid-call mutations, and ambiguity about which compute corresponds to the final answer all become parser concerns. Explicit `finish` payload is the durable contract.
- **Statically declare all decompositions in JSON profiles.** Considered earlier in chain `standalone-b54c6b19` (parent handoff). Rejected because the same field has different meaningful decompositions in different business contexts: `variable_cost_per_unit` for a coffee shop has different components than for a SaaS company. LLM-driven per-context decomposition is required; the constraint is on its outputs (units, optionality, grounding), not on its existence.

## References

- Chain handoffs:
  - `plans/handoffs/HANDOFF_standalone-b54c6b19_decomposition-redesign_2026-05-22.md` (seq 1 — drop dead modes, split `fixed_serving_cost_monthly`).
  - `plans/handoffs/HANDOFF_standalone-b54c6b19_two-layer-formulas_2026-05-22.md` (seq 2 — this design).
- Commits: `c3dfe1b` (refactor that shrunk `AcquisitionMode` to `direct | component_sum`).
- Related ADRs: ADR-0003 (static source preference + dynamic decomposition), ADR-0005 (search subsystem and acquisition policy).
- Code anchors before this ADR:
  - `src/venturescope/ui/calculator.py:260-284` — `Formula`, `FormulaComponent` (to be promoted).
  - `src/venturescope/contracts/parameters.py:122-185` — `AtomicParameter`, `Parameter`, `ParameterComponent`.
  - `src/venturescope/planner/decompose.py:21-48` — `_SYSTEM` prompt, `_DecompositionPlan`.
  - `src/venturescope/planner/acquisition.py:390-462` — `_compose_payload_if_ready`, `_sum_components`.
  - `src/venturescope/search/agent.py:102-127, 510-570` — `finish` tool schema, `_execute_compute`.
  - `src/venturescope/search/compute.py:25-60` — `evaluate_formula`.
