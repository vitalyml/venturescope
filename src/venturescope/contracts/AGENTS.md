# CONTRACTS MODULE KNOWLEDGE

## OVERVIEW

`contracts/` is the home for the shared VentureScope business document
contract. It is the canonical dependency-light model layer used by
router, acquisition, extraction, calculator, UI, and persistence.

Before changing `BusinessSchema`, `Parameter`, profile field policy, computed
metrics, patching, or schema snapshots, read:

- `src/venturescope/contracts/IMPLEMENTATION.md`
- `docs/adr/adr-0002-business-document-contracts.md`

## RESPONSIBILITY

This module owns the future domain contracts:

- `BusinessDocument` as the gradually filled business document.
- `BusinessSchema` as a temporary compatibility alias.
- `Parameter` and related provenance/status/source primitives.
- `AtomicParameter`, `ParameterComponent`, and one-level parameter component
  decomposition for aggregate values.
- `ComputedMetrics` and `CalculationContext`.
- `FieldPatch`, `BusinessSchemaPatch`, `SchemaPatchResult`.
- `ProfileSpec` and field policy models.
- Actor/path ownership rules for schema updates.

## CONSTRAINTS

- Keep this module dependency-light: standard library + Pydantic only.
- Do not import Streamlit, LangGraph, SQLAlchemy repositories, LLM clients, web
  clients, or calculator runtime services from this module.
- Do not store conversation runtime state in `BusinessDocument`.
- Do not let modules mutate `BusinessDocument` directly; all future writes go
  through patch/updater APIs.
- Do not make profile-specific Pydantic document classes for MVP. Profiles are
  masks/policies over one superset document.
- Do not make `Parameter` recursively composite. Component breakdowns are one
  level only: `Parameter.components` contains `ParameterComponent`, whose fields
  use `AtomicParameter`.
- `Parameter.value` remains the canonical aggregate value consumed by
  calculators. Components explain or support the aggregate; they do not replace
  `value`.
- Patch paths should target whole parameters or document-level fields, not
  parameter subfields such as `.value`, `.confidence`, or component internals.
- If `components` or `aggregation` changes, patching resets
  `components_aggregation_valid` to `None`; recalculation/verification may mark
  it `True` or `False` in a later patch.

## MIGRATION RULES

- Real Pydantic models should move here from `venturescope.schema`.
- `venturescope.schema` should remain as a temporary re-export compatibility
  layer until imports are migrated.
- `schema/profiles/` stays in place for the first implementation slice.
- Database names such as `schema_snapshots.business_schema` stay unchanged in
  the first slice.

## TESTS

Focused changes here should run:

```bash
poetry run pytest tests/test_contracts.py tests/test_schema.py tests/test_merge.py tests/test_extractor.py -q
```

If graph behavior is touched, also run:

```bash
poetry run pytest tests/test_graph.py -q
```
