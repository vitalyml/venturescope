---
title: "ADR-0002: Introduce BusinessDocument contracts and controlled patch updates"
status: "Proposed"
date: "2026-05-05"
authors: "VentureScope maintainers"
tags: ["architecture", "decision", "contracts", "schema", "business-document"]
supersedes: ""
superseded_by: ""
---

# ADR-0002: Introduce BusinessDocument contracts and controlled patch updates

## Status

**Proposed** | Accepted | Rejected | Superseded | Deprecated

## Context

VentureScope currently uses `BusinessSchema` as the canonical extracted financial
data shape. It is filled during the conversation by the router and extractor, then
persisted as JSON snapshots.

The next architecture step needs a stronger contract for a gradually filled
business document. Different modules will contribute different parts:

- the router selects the active business profile,
- the acquisition layer obtains input parameters from conversation, user
  questions, web, documents, defaults, or other providers,
- the calculator writes deterministic computed outputs,
- the conversation layer stores raw dialogue for context and audit.

The business document must not become workflow state. Dialogue, routing sessions,
question indices, retries, and assistant replies remain graph/conversation
runtime state. The business document contains extracted and calculated business
facts with provenance.

## Decision

Introduce a dependency-light `venturescope.contracts` module as the future source
of truth for the shared business data contract.

The main domain object will be named `BusinessDocument`. The existing
`BusinessSchema` name remains as a compatibility alias during migration.

The document is a Pydantic object that is gradually filled through controlled
patches. Modules do not mutate it directly. Each module proposes changes, and a
single schema updater validates and applies them atomically.

## Vocabulary

- `BusinessDocument`: the current business facts, assumptions, input parameters,
  profile selection, and computed outputs.
- `BusinessSchema`: legacy compatibility alias for `BusinessDocument`.
- `Conversation`: raw chat history and uncleaned dialogue context.
- `ProfileSpec`: typed model for profile JSON configuration.
- `BusinessProfile`: product concept such as `subscription_recurring`,
  `transactional_retail`, or `project_contract`.
- `Parameter`: one business claim, including value, source, confidence, unit,
  currency, status, dates, and notes.
- `FieldPatch`: one proposed change to a document path.
- `SchemaActor`: the system actor proposing a patch, such as router,
  acquisition, calculator, or direct user edit.

## Core Decisions

### Business Document Scope

`BusinessDocument` is only the business document. It stores:

- active profile name,
- user-provided assumptions,
- normalized input parameters,
- computed outputs,
- provenance and confidence,
- compact alternatives for conflicting candidate values.

It must not store:

- `current_question_index`,
- `router_session`,
- planner/acquisition task queues,
- retry flags,
- `last_user_message`,
- `assistant_reply`,
- hidden agent scratch state.

Those fields remain in LangGraph `ConversationState`, conversation manager state,
or future acquisition task state.

### Contracts Module

Create `src/venturescope/contracts/` as the canonical model layer.

Initial target structure:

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

The contracts module must stay dependency-light. Allowed dependencies:

- standard library,
- Pydantic.

It must not import:

- Streamlit,
- LangGraph,
- SQLAlchemy repositories,
- LLM clients,
- web clients,
- calculator runtime services.

### Compatibility Layer

The real Pydantic models move to `venturescope.contracts`.

The existing `venturescope.schema` module remains temporarily as a compatibility
layer that re-exports the new models.

Example:

```python
from venturescope.contracts.business import BusinessDocument

BusinessSchema = BusinessDocument
```

Profile JSON files stay in `src/venturescope/schema/profiles/` for the first
implementation slice. They can move later when `ProfileSpec` is introduced.

The database names are not renamed in the first slice. `schema_snapshots` and the
`business_schema` JSON column remain as storage legacy names.

### BusinessDocument Fields

The new document keeps the old shape and adds logical revision/profile metadata.

Required additions:

```python
schema_revision: int = 0
input_revision: int = 0
active_profile_name: str | None = None
domain_profile_name: str | None = None
```

`domain_profile_name` is legacy. During the transition:

- if only `domain_profile_name` is set, copy it to `active_profile_name`,
- if only `active_profile_name` is set, copy it to `domain_profile_name`,
- if both are set and differ, validation fails.

`BusinessDocument.empty()` remains available. `BusinessSchema.empty()` works
through the alias.

### Profile Selection

The router chooses an active profile mask, not a different Pydantic document
class.

There is one superset `BusinessDocument`. The active profile defines which paths
are relevant, required, high impact, preferred for acquisition, and used by the
calculator.

Profile changes do not delete existing values. Previously collected values remain
in the document but may become inactive under the new profile.

For MVP, profile JSON versions or hashes are not stored in the document. Old
snapshots are interpreted through the current profile config.

### ProfileSpec

Profile JSON should later be loaded into a strict Pydantic `ProfileSpec`, not a
loose dict.

Target names:

- `required_parameters`: minimum fields for the first useful model,
- `question_order`: default priority order for acquisition/user questions,
- `field_policy`: per-field impact, allowed sources, preferred sources, and
  confidence thresholds.

Legacy profile keys are mapped during transition:

- `critical_parameters` -> `required_parameters`,
- `suggested_question_order` -> `question_order`.

`active_parameters` does not need to be written manually in the first version. It
can be derived from `required_parameters`, `question_order`, field policy keys,
and calculator dependencies.

### Parameter Metadata

`Parameter` remains the central unit of business data. It represents a claim, not
just a value.

Current fields such as `value`, `unit`, `source`, `source_ref`, `confidence`,
`status`, and `notes` remain.

Add:

```python
currency: str | None = None
updated_at: datetime | None = None
effective_period_start: date | None = None
effective_period_end: date | None = None
period_label: str | None = None
```

`Parameter` also supports one-level decomposition for aggregate values such as
initial CAPEX, monthly OPEX, or revenue assumptions.

The canonical aggregate remains in `Parameter.value`. Optional components are
attached to the same parameter:

```python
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

Components use `AtomicParameter`, not `Parameter`, so each component value can
carry source, confidence, dates, unit, currency, and notes without allowing
recursive component trees.

`components_aggregation_valid` records whether the aggregate `Parameter.value`
has been checked against the current components and aggregation. `True` means
consistent, `False` means checked and inconsistent, and `None` means unchecked,
not applicable, or stale.

The patch updater invalidates this flag by resetting it to `None` when
components or aggregation change. Verification/recalculation can then write a
follow-up patch that marks the current decomposition valid or invalid.

If an agent first captures a parameter as a single value and later decomposes it,
it patches the same whole parameter path with the aggregate plus components. For
example, `core.capex_initial.value` stays the calculator-facing total while
`core.capex_initial.components` can explain renovation, equipment, furniture, and
other line items.

Currency uses normalized ISO 4217 uppercase codes, for example `USD`, `EUR`, and
`RSD`.

`core.currency` is the reporting currency for the model. Individual monetary
parameters may have their own currency.

Units stay as strings for MVP, but use canonical strings without embedding
currency, for example:

- `money`,
- `money/month`,
- `money/unit`,
- `units/month`,
- `fraction/month`,
- `days`,
- `months`,
- `count`.

Acquisition normalizes semantic units before writing to the document. For
example, "5 percent monthly" becomes:

```json
{
  "value": 0.05,
  "unit": "fraction/month"
}
```

Currency conversion is handled by the calculator using external FX reference
data.

### Dates And Freshness

`updated_at` records when VentureScope wrote the parameter.

`effective_period_start`, `effective_period_end`, and `period_label` describe the
business/source period for the value.

Example:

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

Freshness is not a permanent field on `Parameter` in MVP. Acquisition or
validation agents decide whether the date is fresh enough for a specific field,
industry, and task. They return warnings or follow-up tasks when a value should
be refreshed.

### Source, Confidence, And Conflicts

Every business value should carry provenance and confidence.

Source priority controls replacement:

```text
user-confirmed/user-provided > document explicit > cited web > model estimate > default
```

The exact policy can be implemented in the updater. Weaker conflicting values do
not silently overwrite stronger current values. They are stored as compact
alternatives/candidates when useful.

Alternatives are not an event log. Previous current values belong in snapshots
or a future patch log, not in the parameter's alternatives list.

User confirmation can promote a prior web/default estimate to a user-backed
current value while preserving the prior source as supporting evidence.

### Completion

Profile completion checks use more than `value is not None`.

Required fields are complete only when they satisfy profile policy:

- allowed source,
- minimum confidence,
- acceptable status,
- confirmation requirements for high-impact fields.

There is a global default confidence threshold, with optional field/profile
overrides.

`required_parameters` means the minimum for the first useful financial model, not
full business completeness for every possible analysis.

### Acquisition

The acquisition module chooses how to obtain missing or weak parameters.

Its source order is policy-guided:

1. extract from existing conversation context,
2. use uploaded/internal documents when available,
3. use the profile's preferred source for that field,
4. use fallback sources.

Conversation history is a source for extraction, but not part of
`BusinessDocument`.

`question_order` is not a rigid script. It is the default priority list.
Acquisition skips already sufficient fields and chooses the next missing or weak
field dynamically.

### Patch Protocol

Modules propose changes. They do not mutate the document directly.

LLM modules may return nested partial document-shaped dicts because that is
easier for structured LLM output. Internally, those partials are converted to
path-based field patches.

Patch paths point to whole parameters or document-level fields, not parameter
subfields.

Good:

```text
core.founding_capital
revenue_streams[0].price_per_unit
active_profile_name
computed.break_even_month
```

Avoid:

```text
core.founding_capital.value
core.founding_capital.confidence
```

For MVP, `FieldPatch` can use one set operation. Clearing a parameter is modeled
as setting it to a missing parameter:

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

### Ownership

Patch permissions are machine-checked by actor and path.

MVP actors:

- `ROUTER`,
- `ACQUISITION`,
- `CALCULATOR`,
- `USER_EDIT`,
- `SYSTEM`.

`actor` describes who in the system proposes the change. `source` inside
`Parameter` describes where the value came from.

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

Ownership rules:

- `ROUTER` can write profile selection fields.
- `ACQUISITION` can write input parameters.
- `USER_EDIT` can write input parameters from structured UI edits.
- `CALCULATOR` can write `computed.*`.
- modules cannot write `schema_revision` directly.
- modules cannot write `input_revision` directly.

The schema updater increments revisions after successful atomic apply.

### Atomic Updates

Patch application is atomic at the patch level.

Flow:

```text
old document
-> copy
-> validate patch paths and ownership
-> apply patch to copy
-> validate full BusinessDocument
-> run profile validation warnings
-> return SchemaPatchResult with new document
```

If any path is forbidden or invalid, the whole patch is rejected.

Source-priority conflicts do not necessarily reject the patch. The updater can
keep the current value and store weaker candidates as alternatives while
returning warnings.

The schema updater is a pure domain service. It does not know about SQLAlchemy,
LangGraph, Streamlit, LLM clients, or DB transactions.

### Revisions

Use two logical revisions:

```python
schema_revision: int
input_revision: int
```

Rules:

- every accepted patch increments `schema_revision`,
- accepted input parameter changes increment `input_revision`,
- accepted active profile changes increment `input_revision`,
- computed-only changes do not increment `input_revision`,
- modules cannot set either revision directly.

Profile changes make computed outputs stale because the same paths may have
different business meaning under a different profile.

### Computed Metrics

`ComputedMetrics` remains one block at the whole-business level. There are no
stream-level computed metrics in the MVP.

Computed fields should eventually be `Parameter[...]`, not bare values, so they
can carry status, confidence, source, currency, and calculation provenance. Bare
values may remain temporarily for compatibility.

Computed confidence is inherited from input assumptions, not always `1.0`.

Add a compact technical calculation context:

```python
class CalculationContext(BaseModel):
    calculator_version: str
    input_revision: int
    fx_rate_date: date | None = None
    fx_rate_refs: list[str] = []
    warnings: list[str] = []
```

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
    }
  }
}
```

When inputs change, do not clear old computed values. They remain as last known
calculations, but they are stale when:

```text
computed.calculation_context.input_revision != document.input_revision
```

### FX Rates

FX rates live in a separate database populated independently, for example once
per day from an API.

`BusinessDocument` stores:

- reporting currency in `core.currency`,
- per-parameter currency where relevant,
- calculation context references to the FX date/pairs used.

The calculator reads FX reference data and records which FX date/refs were used
in `calculation_context`. It should not silently recalculate old snapshots using
new FX rates without creating a new document revision.

### Revenue Streams

`BusinessDocument` supports multiple revenue streams because the current model
already uses `list[RevenueStream]`.

MVP orchestration and profile paths operate on the primary stream:

```text
revenue_streams[0]
```

Additional streams may be stored later, but they do not block primary-stream
completion or first useful calculation.

Computed outputs stay at the business level only.

## First Implementation Slice

The first slice should create the contracts foundation without changing graph or
extractor behavior.

Scope:

1. Create `src/venturescope/contracts/`.
2. Move real Pydantic models from `schema/` into `contracts/`.
3. Add `BusinessDocument` and keep `BusinessSchema` as an alias.
4. Add `active_profile_name` and sync it with legacy `domain_profile_name`.
5. Add `schema_revision` and `input_revision`.
6. Add `Parameter.currency`.
7. Add `Parameter.updated_at`.
8. Add `Parameter.effective_period_start`.
9. Add `Parameter.effective_period_end`.
10. Add `Parameter.period_label`.
11. Add `ComputedMetrics.calculation_context`.
12. Keep `schema/` files as compatibility re-exports.
13. Do not move `schema/profiles/` yet.
14. Update `AGENTS.md`, `src/venturescope/schema/AGENTS.md`, add
    `src/venturescope/contracts/AGENTS.md`, and update `CLAUDE.md`.
15. Run focused model/extractor/graph tests where feasible.

Out of scope for the first slice:

- implementing the full patch updater,
- adding DB patch logs,
- renaming DB tables or columns,
- moving profile JSON files,
- introducing profile version/hash tracking,
- changing conversation graph behavior,
- changing extractor prompt behavior,
- implementing calculator FX lookup.

## Consequences

### Positive

- **POS-001**: The business document becomes a clear shared contract between
  router, acquisition, calculator, UI, and persistence.
- **POS-002**: Workflow state stays out of the business document.
- **POS-003**: Field ownership can be enforced mechanically.
- **POS-004**: Source, confidence, currency, dates, and calculation context make
  outputs explainable.
- **POS-005**: Compatibility aliases allow gradual migration.

### Negative

- **NEG-001**: `BusinessSchema` and `BusinessDocument` coexist temporarily.
- **NEG-002**: `schema/` remains as a compatibility layer until imports and
  profiles are migrated.
- **NEG-003**: The model grows more complex before all patching/calculation
  behavior uses the new metadata.
- **NEG-004**: Without profile version/hash tracking, old snapshots are
  interpreted using current profile configs.

## Alternatives Considered

### Alternative 1: Keep `BusinessSchema` in `venturescope.schema`

- **Description**: Add fields and patching around the existing module.
- **Rejection Reason**: Rejected because `schema` is overloaded and should be
  removable later. A contracts module better expresses the shared boundary
  between independent modules.

### Alternative 2: Create `contracts/schema.py`

- **Description**: Put `BusinessSchema` or `BusinessDocument` in a generic
  contracts schema module.
- **Rejection Reason**: Rejected because `schema` is too ambiguous. Use
  `contracts/business.py` for the business document.

### Alternative 3: Separate Pydantic document classes per profile

- **Description**: Router selects a different Pydantic class for each business
  profile.
- **Rejection Reason**: Rejected for MVP because current profiles fit a superset
  financial model with different masks, required fields, and terminology.
  Separate classes would spread profile branching across extractor, calculator,
  UI, and snapshots.

### Alternative 4: Let modules mutate the document directly

- **Description**: Router, acquisition, and calculator each update the document
  in place.
- **Rejection Reason**: Rejected because ownership, conflicts, source priority,
  atomicity, revision handling, and computed staleness need one consistent
  application point.

### Alternative 5: Store FX rates inside the document

- **Description**: Copy all relevant FX rates into `BusinessDocument`.
- **Rejection Reason**: Rejected because FX rates are external reference data
  maintained in a separate database. The document should store references to the
  FX date/pairs used for calculation, not the whole reference table.

## Open Questions

- Exact `FieldPatch` and `SchemaPatchResult` Pydantic shapes.
- Exact owner allowlist path syntax.
- Exact `ProfileSpec.field_policy` schema.
- Whether computed fields are converted to `Parameter[...]` in the first slice
  or a later compatibility slice.
- Exact tests required for the migration from `schema` to `contracts`.

## References

- **REF-001**: Existing model: `src/venturescope/schema/business.py`
- **REF-002**: Existing parameter primitive: `src/venturescope/schema/base.py`
- **REF-003**: Existing computed placeholder: `src/venturescope/schema/computed.py`
- **REF-004**: Existing profile JSON files: `src/venturescope/schema/profiles/`
- **REF-005**: Conversation state ownership ADR:
  `docs/adr/adr-0001-langgraph-checkpointer-canonical-conversation-state.md`
