# Merge Plan: main + business-document-contract

## Goal

Merge `main` into `business-document-contract` without creating competing runtime
paths.

The merged architecture must have one conversation flow, one canonical business
document contract, and one deterministic calculator integration path:

```text
chat
-> router
-> planner
-> BusinessDocument patches
-> planner-run calculator action
-> snapshot persistence
-> final reply placeholder
```

## Source Of Truth By Area

| Area | Source branch | Decision |
|---|---|---|
| Conversation orchestration | `main` | Keep the planner-based outer graph. |
| Router session runtime | `main` | Keep typed `RouterAdapterSession`. |
| Off-topic intake guard | `main` | Keep the guard before router/planner processing. |
| Planner runtime | `main` | Integrate planner mostly as-is, with small boundary changes. |
| Business document models | `business-document-contract` | `contracts.BusinessDocument` is canonical. |
| Legacy schema imports | `business-document-contract` | `schema/` remains a compatibility layer. |
| Patch ownership | `business-document-contract` | New runtime writes through `apply_schema_patch()`. |
| Subscription calculator | `business-document-contract` | Keep and integrate as a planner action. |
| Database names | `main` | Keep `schema_snapshots` / `business_schema` legacy names. |
| Docs/notebooks | both | Keep both, update only conflicting runtime guidance. |
| `pyproject.toml` / `poetry.lock` | current working tree | Accept as already updated; do not regenerate lock now. |

## Non-Goals For This Merge

- Do not restore the old fixed-question conversation runtime.
- Do not run both `BusinessSchemaExtractor` and planner in the chat flow.
- Do not rename database tables or JSON columns from `schema` to `document`.
- Do not build a full report generator.
- Do not introduce a calculator registry/plugin framework yet.
- Do not parse calculator error strings into structured field codes in this merge.

## Runtime Architecture

### Conversation Graph

Module: `src/venturescope/conversation/graph.py`

Use the `main` planner-based outer flow:

```text
route_if_needed
-> planner_step
-> persist
```

Do not restore the old nodes:

```text
extract_if_applicable
decide_stop
compose_reply
advance
```

The old runtime fields should not return:

```text
profile_questions
current_question_index
retry_current_question
extraction_error
```

### Router Profile Patch

When router resolves a profile, `conversation/graph.py` applies a router-owned
patch to the business document:

```python
BusinessSchemaPatch(
    actor=SchemaActor.ROUTER,
    changes=[FieldPatch(path="active_profile_name", payload=profile_name)],
)
```

The resulting `new_schema` must contain:

```text
active_profile_name == profile_name
domain_profile_name == profile_name
schema_revision == 1
input_revision == 1
```

`detected_profile` remains in `ConversationState` as runtime state, but the
business document stores the canonical active profile metadata.

### Planner Bootstrap

Modules:

- `src/venturescope/planner/__init__.py`
- `src/venturescope/planner/agent.py`

The first planner call should accept an already profile-patched `prior_schema`.

Bootstrap rule:

```text
idea is not None -> first planner invocation
user_message is not None -> resume from ask_user interrupt
else -> inspect current planner snapshot
```

When `prior_schema` is provided on bootstrap, planner uses it instead of creating
a new empty document. This preserves the router patch and revision history.

`empty_schema_for_profile()` remains a fallback for direct planner tests/manual
usage, but it must create a contract-correct document through `BusinessDocument`
and a router patch when a profile name is present.

## BusinessDocument Write Rules

Module: `src/venturescope/planner/schema_adapter.py`

Planner should remain close to the `main` implementation. The write boundary is
the adapter:

```text
FieldEvidence
-> full Parameter payload
-> BusinessSchemaPatch(actor=SchemaActor.ACQUISITION)
-> apply_schema_patch()
```

`merge_evidence()` should no longer mutate nested dictionaries directly.

Planner semantic checks stay in planner:

- low confidence,
- zero numeric value,
- currency mismatch,
- capex/rent sanity checks.

Contracts checks stay in contracts:

- path exists,
- actor can write the path,
- payload validates,
- protected revision fields cannot be directly written.

If `apply_schema_patch()` rejects a planner field patch, `merge_evidence()` raises
a normal merge error. Existing planner retry/error handling records it as
`no_data`.

Revision rule:

```text
ROUTER profile patch -> schema_revision +1, input_revision +1
ACQUISITION field patch -> schema_revision +1, input_revision +1
CALCULATOR computed patch -> schema_revision +1, input_revision unchanged
```

Do not clear `computed` when inputs change. Computed results are valid only when:

```text
computed.subscription_recurring.calculation_context.input_revision
== document.input_revision
```

## Extractor Policy

Modules:

- `src/venturescope/extraction/*`
- `tests/test_extractor.py`

Keep `BusinessSchemaExtractor` and extraction tests as library/legacy coverage.
Do not call `BusinessSchemaExtractor` from `conversation/graph.py`.

Runtime acquisition owner:

```text
planner
```

Legacy module status:

```text
kept, tested, not in production chat flow
```

## Calculator Integration

Modules:

- `src/venturescope/planner/schema.py`
- `src/venturescope/planner/agent.py`
- `src/venturescope/planner/prompts.py`
- `src/venturescope/planner/config.py`
- `src/venturescope/calculators/subscription_recurring.py`

Calculator is a planner action, not an outer conversation graph step.

Add planner action:

```python
Action = Literal["search", "reflect", "ask_user", "calculate", "finish"]
```

Calculator selection is a simple profile-name mapping:

```text
subscription_recurring -> calculate_subscription_recurring
other profiles -> no calculator yet
```

Do not introduce a registry/plugin system in this merge.

### Calculate Flow

```text
planner decides inputs look complete
-> planner action calculate
-> calculator runs
-> calculator writes computed.* through SchemaActor.CALCULATOR
-> planner inspects calculator status
```

If the LLM planner chooses `finish` for a profile that has a calculator and no
successful calculation exists yet, force `calculate` before allowing finish.

If calculator returns `SUCCESS`:

```text
state["schema"] = calculated BusinessDocument
last_calculation_status = "SUCCESS"
last_calculation_errors = []
next finish is allowed
```

If calculator returns `BLOCKED`:

```text
state["schema"] = BusinessDocument with computed.subscription_recurring BLOCKED
last_calculation_status = "BLOCKED"
last_calculation_errors = computed.errors
planner must continue
```

After `BLOCKED`, planner must not immediately finish. If it chooses `finish`,
replace the decision with `reflect` so planner gets another chance to identify a
missing input.

If calculator raises an unexpected exception:

```text
last_calculation_status = "ERROR"
last_calculation_errors = ["calculator failed: <error class>"]
planner aborts/fails
```

Do not log raw user content.

### Calculator Feedback To User

Planner prompt must include structured calculator feedback:

```text
last_calculation_status
last_calculation_errors
```

When `last_calculation_status == "BLOCKED"` and planner asks the user another
question, the question must explicitly say that the model was already attempted.

Good example:

```text
I tried to run the subscription financial model, but it still needs your expected
monthly churn rate. What monthly churn rate should I use?
```

Bad example:

```text
What is your monthly churn rate?
```

### Calculation Attempt Limit

Module: `src/venturescope/planner/config.py`

Add planner setting:

```python
max_calculation_attempts: int = 5
```

Planner state tracks:

```python
calculation_attempts: int
last_calculation_status: str | None
last_calculation_errors: list[str]
```

After 5 blocked/error calculation attempts, planner aborts instead of looping
forever.

### Calculator Runtime Settings

Module: `src/venturescope/config.py`

Add app settings:

```python
calculator_projection_months: int = 24
calculator_monte_carlo_runs: int = 500
calculator_random_seed: int = 42
```

Add `.env.example` entries:

```text
VENTURESCOPE_CALCULATOR_PROJECTION_MONTHS=24
VENTURESCOPE_CALCULATOR_MONTE_CARLO_RUNS=500
VENTURESCOPE_CALCULATOR_RANDOM_SEED=42
```

Planner calculate node reads these values through `get_settings()` and passes
them into `calculate_subscription_recurring()`.

Calculator itself remains a pure function and does not read environment
variables.

## Final Reply Placeholder

Module: `src/venturescope/conversation/graph.py`

Outer conversation graph does not run calculators. It only reads computed status
from `result.new_schema` when composing the final reply.

If `computed.subscription_recurring.status == "SUCCESS"`, append:

```text
Financial model calculated. Report generation is not implemented yet.
```

Do not build a report in this merge.

## Persistence

Modules:

- `src/venturescope/db/repositories.py`
- `src/venturescope/conversation/manager.py`

Keep existing DB names:

```text
schema_snapshots
business_schema
```

The JSON payload shape becomes `BusinessDocument`:

```json
{
  "schema_revision": 3,
  "input_revision": 3,
  "active_profile_name": "subscription_recurring",
  "domain_profile_name": "subscription_recurring",
  "core": {},
  "revenue_streams": [],
  "customer_dynamics": {},
  "computed": {}
}
```

No Alembic rename is part of this merge.

## Tests

Minimum test target for this merge:

```bash
poetry run pytest tests/test_graph.py tests/planner tests/test_contracts.py tests/test_subscription_recurring_calculator.py
```

If that is too heavy for the immediate merge loop, reduce to:

```bash
poetry run pytest tests/planner/test_schema_adapter.py tests/test_contracts.py
```

Test ownership:

| Test area | Responsibility |
|---|---|
| `tests/test_graph.py` | router -> planner -> persist orchestration and final reply placeholder |
| `tests/planner/*` | planner decisions, schema adapter patches, calculator action loop |
| `tests/test_contracts.py` | BusinessDocument aliases, patch ownership, revisions |
| `tests/test_subscription_recurring_calculator.py` | deterministic calculator behavior |
| `tests/test_extractor.py` | legacy extractor/library compatibility |

Graph tests should not assert old runtime fields:

```text
profile_questions
current_question_index
retry_current_question
extraction_error
```

Planner/schema adapter tests should assert contract-aware writes and revision
increments.

## Agent Docs

Modules:

- `AGENTS.md`
- `src/venturescope/schema/AGENTS.md`

Merge docs into the new architecture:

```text
conversation/ = router + planner orchestration
planner/ = acquisition + calculator action loop
contracts/ = canonical BusinessDocument + patch ownership
schema/ = compatibility exports + profile JSON
calculators/ = deterministic financial calculators
```

Remove conflict markers and stale fixed-question-runtime guidance.

## Implementation Order

1. Resolve `conversation/graph.py` around the `main` planner runtime and add
   router profile patching.
2. Update `planner/schema_adapter.py` so field writes and profile fallback use
   `apply_schema_patch()`.
3. Update planner bootstrap in `planner/__init__.py` and `planner/agent.py` to
   accept initial `prior_schema`.
4. Add planner calculator action, calculator state feedback, max attempts, and
   prompt guidance.
5. Add calculator runtime settings to `config.py` and `.env.example`.
6. Update final reply placeholder in `conversation/graph.py`.
7. Update tests for graph, planner schema adapter, and planner calculator loop.
8. Resolve `AGENTS.md` and `src/venturescope/schema/AGENTS.md`.
9. Run the minimum test target.

## Acceptance Criteria

- There is one chat runtime path: router -> planner -> persist.
- Planner writes business inputs through `SchemaActor.ACQUISITION` patches.
- Router writes profile metadata through `SchemaActor.ROUTER` patches.
- Subscription calculator runs only as a planner `calculate` action.
- Calculator `SUCCESS` enables planner finish.
- Calculator `BLOCKED` loops back to planner with explicit user notification.
- Calculator `ERROR` aborts/fails without logging raw user content.
- Snapshots persist a `BusinessDocument` JSON payload under existing DB names.
- Final reply includes the report placeholder after successful calculation.
- Old extractor remains in the repo but is not called by conversation runtime.
