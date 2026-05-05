# SCHEMA MODULE KNOWLEDGE

## OVERVIEW

`schema/` defines the canonical financial data contract consumed by extraction, profile question flow, snapshots, and tests.

`schema/` is a compatibility layer for the new
`venturescope.contracts` module. Before changing `BusinessSchema`, `Parameter`,
computed metrics, profile field policy, or schema patching, read:

- `src/venturescope/contracts/IMPLEMENTATION.md`
- `docs/adr/adr-0002-business-document-contracts.md`

## STRUCTURE

```text
schema/
├── base.py                 # generic Parameter and status types
├── core.py                 # shared business context, team, capital, opex
├── revenue.py              # revenue stream model
├── customer_dynamics.py    # CAC, retention, churn, lifetime fields
├── computed.py             # optional output metrics; extraction must not write here
├── business.py             # aggregate BusinessSchema + completeness
└── profiles/               # JSON profile definitions loaded by name
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Add a schema field | relevant model file + `business.py` | Keep defaults as missing `Parameter[...]` where applicable. |
| Plan/migrate contract models | `src/venturescope/contracts/IMPLEMENTATION.md`, `docs/adr/adr-0002-business-document-contracts.md` | Canonical home is `venturescope.contracts`; keep `schema` compatibility during migration. |
| Change completeness | `business.py` | `BusinessSchema.completeness()` iterates `Parameter` objects. |
| Add/change profile | `profiles/*.json`, `profiles/__init__.py` | Loader uses `Path.with_name(f"{name}.json")`. |
| Change question mapping | `conversation/state.py`, profile JSON | Profile fields must map to schema paths or be intentionally conversational-only. |
| Change extraction validation | `extraction/extractor.py`, `extraction/merge.py` | Merged output must instantiate `BusinessSchema`. |

## PROFILE JSON CONTRACT

Profiles use these keys and tests expect them:

- `name`
- `display_name`
- `description`
- `terminology`
- `critical_parameters`
- `sanity_ranges`
- `suggested_question_order`
- `defaults_hints`

`critical_parameters` paths use dotted/indexed schema paths such as `revenue_streams[0].price_per_unit`.

## CONVENTIONS

- Use Pydantic v2 models.
- Keep `BusinessDocument` compatibility in mind: `BusinessSchema` is an alias during migration.
- Represent missing collected values with `Parameter[...]`, not bare `None`, for user-answerable inputs.
- `BusinessSchema.empty()` should produce a valid, mostly missing schema for tests and new conversations.
- Extraction returns sparse partials, then `deep_merge` preserves prior non-null values and validates the full result.
- `ComputedMetrics` is output-only for later financial calculations; extraction prompts explicitly avoid writing into it.

## ANTI-PATTERNS

- Do not rename canonical fields without updating profile paths, prompt mapping, extraction tests, and snapshots expectations.
- Do not introduce app/db/LangGraph/LLM dependencies into future contract models.
- Do not store conversation runtime state such as question index, router session, retry flags, or assistant replies in the business document.
- Do not add profile fields that cannot render through `PromptBuilder.build_question_text()`.
- Do not make `customer_segment` a schema extraction target unless the conversation mapping changes intentionally.
- Do not rely on profile loader validation; malformed JSON will surface at runtime/tests.

## TESTS

- `tests/test_schema.py` checks profile loading and required profile keys.
- `tests/test_prompts.py` checks question rendering from profile terminology.
- `tests/test_merge.py` checks recursive/list/Parameter-shaped merge semantics.
- `tests/test_extractor.py` checks structured extraction validation and error handling.
