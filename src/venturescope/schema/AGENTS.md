# SCHEMA MODULE KNOWLEDGE

## OVERVIEW

`schema/` preserves compatibility exports and profile JSON consumed by planner extraction, router profiles, snapshots, prompts, and tests. The canonical financial data contract lives in `venturescope.contracts`.

`schema/` is a compatibility layer for the new
`venturescope.contracts` module. Before changing `BusinessSchema`, `Parameter`,
computed metrics, profile field policy, or schema patching, read:

- `src/venturescope/contracts/IMPLEMENTATION.md`
- `docs/adr/adr-0002-business-document-contracts.md`

## STRUCTURE

```text
schema/
├── base.py                 # generic Parameter and status/source types
├── core.py                 # shared business context, team, capital, opex
├── revenue.py              # revenue stream model
├── customer_dynamics.py    # CAC, retention, churn, lifetime fields
├── computed.py             # optional output metrics; extraction must not write here
├── business.py             # aggregate BusinessSchema + completeness
└── profiles/               # JSON profile definitions loaded by router/planner
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Add a schema field | `src/venturescope/contracts/` + compatibility export | Keep user-answerable values as missing `Parameter[...]`. |
| Plan/migrate contract models | `src/venturescope/contracts/IMPLEMENTATION.md`, `docs/adr/adr-0002-business-document-contracts.md` | Canonical home is `venturescope.contracts`; keep `schema` compatibility during migration. |
| Change completeness | `business.py` | `BusinessSchema.completeness()` iterates nested `Parameter` objects. |
| Add/change profile | `profiles/*.json`, `profiles/__init__.py` | Loader uses profile names and router skips `generic` for final classification. |
| Change critical fields | profile JSON + `planner/agent.py` | Critical paths drive planner target selection and completion. |
| Change extraction validation | `planner/schema_adapter.py`, `extraction/merge.py` | Merged output must instantiate `BusinessDocument`/`BusinessSchema`. |
| Change prompts | `planner/prompts.py`, `router/prompts.py` | Keep dotted paths and terminology consistent with JSON profiles. |

## PROFILE JSON CONTRACT

Profiles use these keys and tests expect them:

- `name`
- `display_name`
- `description`
- `terminology`
- `critical_parameters`
- `sanity_ranges`
- suggested question sequence / prompt-facing fields
- `defaults_hints`

`critical_parameters` paths use dotted/indexed schema paths such as `revenue_streams[0].price_per_unit`.

## CONVENTIONS

- Use Pydantic v2 models.
- Keep `BusinessDocument` compatibility in mind: `BusinessSchema` is an alias during migration.
- Represent missing collected values with `Parameter[...]`, not bare `None`, for user-answerable inputs.
- `BusinessSchema.empty()` should produce a valid, mostly missing schema for tests and new conversations.
- Planner returns sparse field evidence, then merge utilities preserve prior non-null values and validate the full result.
- `ComputedMetrics` is output-only for later financial calculations; prompts must avoid writing into it.
- Profile terminology should use English UI-facing labels even if internal names are concise identifiers.

## ANTI-PATTERNS

- Do not rename canonical fields without updating profile paths, planner prompts, router profile context, tests, and snapshot expectations.
- Do not introduce app/db/LangGraph/LLM dependencies into future contract models.
- Do not store conversation runtime state such as router session, planner target field, retry flags, or assistant replies in the business document.
- Do not add profile fields that cannot render through prompt builders or planner field docs.
- Do not make `customer_segment` a schema extraction target unless conversation/planner mapping changes intentionally.
- Do not rely on profile loader validation alone; malformed JSON should be caught by targeted tests.
- Do not let router final profiles include `generic`; it is a fallback/context profile, not a concrete result.

## TESTS

- `tests/test_schema.py` checks profile loading and required profile keys.
- `tests/test_prompts.py` checks question/prompt rendering from profile terminology.
- `tests/test_merge.py` checks recursive/list/Parameter-shaped merge semantics.
- `tests/test_extractor.py` checks structured extraction validation and error handling.
- `tests/planner/` checks evidence merge behavior against schema paths.
