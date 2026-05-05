# BusinessDocument Contracts Implementation Specification

This file is the working implementation guide for the `venturescope.contracts`
module. It translates ADR-0002 into concrete code-level expectations so that
different coding agents make compatible choices.

Authoritative architecture record:

- `docs/adr/adr-0002-business-document-contracts.md`

## Goal

Create a shared, dependency-light contract layer for VentureScope's business
document.

The business document is a gradually filled Pydantic object. It contains
business facts, assumptions, provenance, profile selection, and calculated
outputs. It does not contain conversation runtime state.

The target object is:

```python
from venturescope.contracts.business import BusinessDocument
```

The old name remains available during migration:

```python
BusinessSchema = BusinessDocument
```

## Non-Goals

Do not implement these in the first slice:

- DB table or column renames.
- Full patch/updater behavior.
- Patch log persistence.
- Profile JSON relocation.
- Profile version/hash tracking.
- Calculator FX lookup.
- Conversation graph behavior changes.
- Extractor prompt changes.

## Target Package Shape

Create these files as the implementation grows:

```text
src/venturescope/contracts/
├── __init__.py
├── parameters.py
├── core.py
├── revenue.py
├── customer_dynamics.py
├── computed.py
├── business.py
├── patches.py
├── profiles.py
└── ownership.py
```

The module must not depend on app/runtime infrastructure. Allowed dependencies:

- standard library,
- Pydantic.

Forbidden dependencies:

- Streamlit,
- LangGraph,
- SQLAlchemy repositories,
- LLM clients,
- router clients,
- web clients,
- calculator runtime services.

## Migration Strategy

### Slice 1: Move Models And Preserve Compatibility

Move the real Pydantic models from `venturescope.schema` to
`venturescope.contracts`.

Target mapping:

| Current | Target |
|---|---|
| `schema/base.py` | `contracts/parameters.py` |
| `schema/core.py` | `contracts/core.py` |
| `schema/revenue.py` | `contracts/revenue.py` |
| `schema/customer_dynamics.py` | `contracts/customer_dynamics.py` |
| `schema/computed.py` | `contracts/computed.py` |
| `schema/business.py` | `contracts/business.py` |

Keep `schema/` files as thin re-export compatibility modules.

Example:

```python
# src/venturescope/schema/business.py
from venturescope.contracts.business import BusinessDocument

BusinessSchema = BusinessDocument

__all__ = ["BusinessDocument", "BusinessSchema"]
```

Do not move `schema/profiles/` in the first slice.

Do not mass-update every import in the first slice. Existing imports from
`venturescope.schema` should continue working. New code should import from
`venturescope.contracts`.

### Slice 2: Patch Models And Updater

Add `FieldPatch`, `BusinessSchemaPatch`, `SchemaPatchResult`, `SchemaActor`, and
`apply_schema_patch`.

The updater must be a pure domain service with no persistence/runtime imports.

### Slice 3: ProfileSpec

Introduce typed `ProfileSpec` loading and validation while preserving legacy JSON
keys.

### Slice 4: Import Migration

Gradually migrate internal code from `venturescope.schema` imports to
`venturescope.contracts` imports.

### Slice 5: Remove Legacy Schema Module

Only after all imports and profile loading have moved, delete the compatibility
layer.

## BusinessDocument

`BusinessDocument` is the canonical business data object.

It should initially preserve the old `BusinessSchema` shape:

```python
class BusinessDocument(BaseModel):
    core: CoreSchema
    revenue_streams: list[RevenueStream]
    customer_dynamics: CustomerDynamics | None
    computed: ComputedMetrics | None
```

Add metadata fields:

```python
schema_revision: int = 0
input_revision: int = 0
active_profile_name: str | None = None
domain_profile_name: str | None = None
```

`domain_profile_name` is legacy. Keep it during migration.

### Profile Name Sync

Add a Pydantic model validator with these rules:

| Input | Result |
|---|---|
| only `domain_profile_name` is set | copy it to `active_profile_name` |
| only `active_profile_name` is set | copy it to `domain_profile_name` |
| both are set to the same value | valid |
| both are set to different values | validation error |

Example valid input:

```json
{
  "domain_profile_name": "subscription_recurring"
}
```

Validated output:

```json
{
  "active_profile_name": "subscription_recurring",
  "domain_profile_name": "subscription_recurring"
}
```

Example invalid input:

```json
{
  "active_profile_name": "subscription_recurring",
  "domain_profile_name": "project_contract"
}
```

### Empty Document

Keep:

```python
BusinessDocument.empty()
BusinessSchema.empty()
```

`BusinessDocument.empty()` should produce a valid mostly-missing document. It
should remain compatible with existing tests that expect:

- `core=CoreSchema()`,
- one default `RevenueStream`,
- `customer_dynamics=CustomerDynamics()`,
- `computed=None` unless explicitly calculated.

## Parameter

`Parameter[T]` is the central unit of business data. It represents a claim about
a value, not just the value itself.

Keep current fields:

```python
value: T | None = None
unit: str | None = None
valid_range: tuple[float, float] | None = None
source: SourceType | None = None
source_ref: str | None = None
confidence: float | None = None
status: ParameterStatus = ParameterStatus.MISSING
collected_at_iteration: int | None = None
is_high_impact: bool = False
notes: str | None = None
```

Add:

```python
currency: str | None = None
updated_at: datetime | None = None
effective_period_start: date | None = None
effective_period_end: date | None = None
period_label: str | None = None
```

Add one-level decomposition support:

```python
class AtomicParameter(BaseModel, Generic[T]):
    value: T | None = None
    unit: str | None = None
    currency: str | None = None
    source: SourceType | None = None
    source_ref: str | None = None
    confidence: float | None = None
    status: ParameterStatus = ParameterStatus.MISSING
    collected_at_iteration: int | None = None
    is_high_impact: bool = False
    updated_at: datetime | None = None
    effective_period_start: date | None = None
    effective_period_end: date | None = None
    period_label: str | None = None
    notes: str | None = None


class ParameterComponent(BaseModel):
    key: str
    label: AtomicParameter[str]
    category: AtomicParameter[str]
    value: AtomicParameter[float]
    attributes: dict[str, AtomicParameter[str | int | float | bool]]
    notes: str | None = None


class Parameter(AtomicParameter[T], Generic[T]):
    aggregation: ParameterAggregation | None = None
    components_aggregation_valid: bool | None = None
    components: list[ParameterComponent] = []
```

`Parameter.value` remains the canonical aggregate value consumed by calculators.
When `components` is non-empty, the parameter is decomposed for explanation,
acquisition, or later recalculation. Components deliberately use
`AtomicParameter`, not `Parameter`, so decomposition is one level only.

`components_aggregation_valid` records whether `Parameter.value` has been
checked against the current `components` under the current `aggregation`:

- `True`: checked and consistent,
- `False`: checked and inconsistent,
- `None`: not checked, not applicable, or stale.

Patch application resets `components_aggregation_valid` to `None` whenever the
parameter's `components` or `aggregation` changes. A later patch can mark it
valid or invalid after recalculation/verification.

Example:

```json
{
  "value": 54000,
  "unit": "money",
  "currency": "EUR",
  "source": "CALCULATED",
  "aggregation": "SUM",
  "components_aggregation_valid": true,
  "components": [
    {
      "key": "renovation",
      "label": {"value": "Renovation", "source": "USER"},
      "value": {
        "value": 30000,
        "unit": "money",
        "currency": "EUR",
        "source": "USER",
        "confidence": 0.8
      }
    }
  ]
}
```

### Confidence

Validate confidence remains in `[0.0, 1.0]`.

### Currency

`currency` is optional because non-monetary parameters do not use it.

When set, it must be a normalized ISO 4217 uppercase code:

```text
USD
EUR
RSD
RUB
```

Recommended validation:

- uppercase ASCII letters,
- exactly 3 characters.

Do not infer currency in the Pydantic validator. Inference belongs to
acquisition/extraction code.

### Units

`unit` remains a string in MVP, but values should use canonical strings without
embedding currency.

Examples:

```text
money
money/month
money/unit
money/customer
units/month
fraction/month
days
months
count
```

Examples:

```json
{
  "value": 300000,
  "unit": "money/month",
  "currency": "RSD"
}
```

```json
{
  "value": 0.05,
  "unit": "fraction/month"
}
```

### Dates

`updated_at` is system time: when VentureScope recorded the parameter.

`effective_period_start`, `effective_period_end`, and `period_label` describe
the business/source period for the value.

Example for a 2024 benchmark:

```json
{
  "value": 200,
  "unit": "money/unit",
  "currency": "RUB",
  "source": "WEB",
  "confidence": 0.72,
  "updated_at": "2026-05-05T10:30:00Z",
  "effective_period_start": "2024-01-01",
  "effective_period_end": "2024-12-31",
  "period_label": "2024",
  "notes": "Average coffee cup price in Moscow in 2024."
}
```

Do not add a permanent `freshness` field in MVP. Freshness is context-specific
and should be evaluated by acquisition/validation logic.

## Source And Status

Keep source as the origin of the value:

```python
class SourceType(str, Enum):
    USER = "USER"
    DOCUMENT = "DOCUMENT"
    WEB = "WEB"
    DEFAULT = "DEFAULT"
    CALCULATED = "CALCULATED"
```

Actor and source are different:

- actor: which system module proposes a patch,
- source: where the value came from.

Example:

```json
{
  "actor": "ACQUISITION",
  "changes": [
    {
      "path": "core.founding_capital",
      "payload": {
        "value": 10000,
        "unit": "money",
        "currency": "EUR",
        "source": "USER",
        "confidence": 0.95
      }
    }
  ]
}
```

Status should continue to distinguish missing, found, low-confidence, fallback,
asked, and calculated states. A separate `NEEDS_CONFIRMATION` status can be added
later if derived rules become too awkward.

MVP derived rule:

```text
status = FOUND_LOW_CONFIDENCE
and is_high_impact = true
and source in {WEB, DEFAULT}
=> needs confirmation
```

## Alternatives And Conflicts

Future `Parameter` may include compact alternatives/candidates.

Alternatives are for competing or supporting candidate values, not a complete
history of prior values.

Current value history belongs in:

- `schema_snapshots`,
- future patch logs.

Do not implement a heavy evidence graph inside `Parameter` in MVP.

## ComputedMetrics

MVP keeps one `ComputedMetrics` block at the whole-business level. Do not add
stream-level computed metrics now.

Add:

```python
class CalculationContext(BaseModel):
    calculator_version: str
    input_revision: int
    fx_rate_date: date | None = None
    fx_rate_refs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
```

Then:

```python
class ComputedMetrics(BaseModel):
    calculation_context: CalculationContext | None = None
    ...
```

Existing computed metric fields may remain bare values temporarily for
compatibility. Target architecture should wrap computed values in `Parameter[...]`
so calculated outputs can carry status, confidence, source, unit, and currency.

Computed confidence should be inherited from input assumptions, not always set to
`1.0`.

Example:

```json
{
  "computed": {
    "calculation_context": {
      "calculator_version": "v1",
      "input_revision": 7,
      "fx_rate_date": "2026-05-05",
      "fx_rate_refs": [
        "fx_rates:2026-05-05:USD:EUR",
        "fx_rates:2026-05-05:RSD:EUR"
      ],
      "warnings": [
        "Revenue projection uses user-estimated initial units."
      ]
    },
    "break_even_month": 14
  }
}
```

## Revisions

Use two logical revisions:

```python
schema_revision: int
input_revision: int
```

Rules:

- Every accepted patch increments `schema_revision`.
- Input parameter changes increment `input_revision`.
- Active profile changes increment `input_revision`.
- Computed-only changes do not increment `input_revision`.
- Modules cannot set either revision directly.
- The updater owns revision increments.

Computed data is stale when:

```python
document.computed.calculation_context.input_revision != document.input_revision
```

Do not clear old computed values when inputs change. Keep them as last known
calculations, but treat them as stale through the revision mismatch.

## ProfileSpec

Profiles are masks and policies over one superset `BusinessDocument`. They are
not separate Pydantic document classes.

Target typed model:

```python
class ProfileSpec(BaseModel):
    name: str
    display_name: str
    description: str
    terminology: dict[str, str]
    required_parameters: list[str]
    question_order: list[str]
    sanity_ranges: dict[str, tuple[float, float]]
    defaults_hints: dict[str, Any]
    field_policy: dict[str, FieldPolicy] = Field(default_factory=dict)
```

Legacy JSON keys:

```text
critical_parameters -> required_parameters
suggested_question_order -> question_order
```

`active_parameters` can be derived for MVP from:

- `required_parameters`,
- `question_order`,
- `field_policy` keys,
- calculator dependencies.

`required_parameters` means minimum data for the first useful financial model.
It does not mean full business completeness for all possible analysis.

Completion checks must consider:

- value presence,
- status,
- source policy,
- confidence threshold,
- confirmation requirements.

## Field Policy

Profile-specific field policy should eventually describe:

- impact level,
- preferred sources,
- fallback sources,
- allowed completion sources,
- minimum confidence for completion,
- whether estimates can complete the field,
- supported units.

Example shape:

```json
{
  "field_policy": {
    "customer_dynamics.monthly_churn_rate": {
      "impact": "HIGH",
      "preferred_sources": ["USER"],
      "fallback_sources": ["WEB"],
      "min_confidence_for_completion": 0.75,
      "allow_estimate_for_completion": false,
      "supported_units": ["fraction/month", "percent/month"]
    }
  }
}
```

Impact belongs to active profile policy. It is not a universal property of a
field across all profiles.

## Patch Protocol

Modules propose patches. They do not mutate the document directly.

LLM outputs may stay as nested partial document-shaped dicts. Convert them to
path-based field patches before applying.

Good internal patch paths:

```text
active_profile_name
core.founding_capital
revenue_streams[0].price_per_unit
customer_dynamics.monthly_churn_rate
computed.break_even_month
```

Avoid subfield paths:

```text
core.founding_capital.value
core.founding_capital.confidence
```

Paths should address a full `Parameter` or a document-level field.

MVP `FieldPatch` can be simple:

```python
class FieldPatch(BaseModel):
    path: str
    payload: Any
```

MVP `BusinessSchemaPatch`:

```python
class BusinessSchemaPatch(BaseModel):
    actor: SchemaActor
    changes: list[FieldPatch]
    reason: str | None = None
```

Clearing a field is represented as setting a missing parameter:

```json
{
  "path": "core.founding_capital",
  "payload": {
    "value": null,
    "status": "MISSING",
    "source": "USER",
    "notes": "User removed incorrect value."
  }
}
```

## Ownership

Target actors:

```python
class SchemaActor(str, Enum):
    ROUTER = "ROUTER"
    ACQUISITION = "ACQUISITION"
    CALCULATOR = "CALCULATOR"
    USER_EDIT = "USER_EDIT"
    SYSTEM = "SYSTEM"
```

Ownership rules:

| Actor | Can write |
|---|---|
| `ROUTER` | `active_profile_name`, legacy `domain_profile_name` if needed |
| `ACQUISITION` | input parameters under `core`, `revenue_streams`, `customer_dynamics` |
| `USER_EDIT` | structured user edits to input parameters |
| `CALCULATOR` | `computed.*` |
| `SYSTEM` | migration/internal maintenance only |

Protected fields:

- `schema_revision`,
- `input_revision`.

Only the updater changes protected revision fields.

## Updater Behavior

`apply_schema_patch` must be pure domain logic.

Flow:

```text
old document
-> copy
-> validate patch paths
-> validate actor ownership
-> normalize/validate payloads
-> apply to copy
-> validate full BusinessDocument
-> evaluate profile warnings where available
-> increment schema_revision/input_revision
-> return SchemaPatchResult
```

Patch application is atomic. If any path is invalid or forbidden, reject the
whole patch.

Source-priority conflicts may keep the current value, store a candidate, and
return warnings instead of rejecting.

## FX Reference Data

FX rates live outside `BusinessDocument`, in a separate database/table populated
independently.

The document stores:

- reporting currency in `core.currency`,
- per-parameter currency where relevant,
- calculation context references to FX data used.

The calculator must record FX references in `CalculationContext`:

```json
{
  "fx_rate_date": "2026-05-05",
  "fx_rate_refs": [
    "fx_rates:2026-05-05:USD:EUR"
  ]
}
```

Do not silently recalculate old snapshots with new FX rates without producing a
new document revision.

## Acquisition Rules

The acquisition layer chooses how to fill fields. It should use this source order
unless profile policy says otherwise:

1. existing conversation context,
2. uploaded/internal documents,
3. preferred profile source,
4. fallback sources.

Conversation history is source material. It is not part of `BusinessDocument`.

`question_order` is a default priority list, not a rigid script. Skip fields that
are already sufficiently complete.

## Calculator Rules

The calculator writes only `computed.*`.

It reads input parameters, converts currencies using external FX reference data,
and writes calculated outputs plus `CalculationContext`.

It should refuse to calculate when required units or currencies are unsupported
or missing. It should return warnings/dependency gaps rather than guessing.

## Persistence Rules

Do not rename current storage in the first slice:

- keep `schema_snapshots`,
- keep the `business_schema` JSON column.

The persistence/application layer owns snapshots. The contracts updater does not
write to the database.

Future `SchemaPatchResult` should contain enough data to support patch-log
persistence later:

```python
changed_paths: list[str]
warnings: list[str]
rejected_reason: str | None
actor: SchemaActor
```

## Agent Checklist

Before changing this area, verify:

- Does the change keep conversation runtime state out of `BusinessDocument`?
- Does it preserve `BusinessSchema` compatibility where old code still imports
  it?
- Does it avoid imports from app/db/langgraph/llm runtime modules?
- Does it preserve profile-as-mask rather than profile-specific document classes?
- Does it keep DB names unchanged unless a migration is explicitly requested?
- Are currency and units represented separately?
- Are effective business periods represented with start/end rather than a single
  date?
- Are computed values tied to `input_revision` through `CalculationContext`?

## Focused Verification

For model-only changes:

```bash
poetry run pytest tests/test_schema.py tests/test_merge.py tests/test_extractor.py -q
```

For graph/extraction behavior changes:

```bash
poetry run pytest tests/test_graph.py -q
```

For full local verification:

```bash
make lint
make test
```
