# Current Planner Behavior

This document describes the planner as it works in the current codebase.

It is runtime-focused: it explains how one planner turn starts, how the nested
planner graph moves through its nodes, what data it owns, how it asks the user
for information, when it searches, and how it decides that a turn is done or
aborted.

## Purpose

The planner collects raw business inputs into the business document after the
router has selected a profile.

It owns:

- field-by-field acquisition
- region and currency confirmation
- decomposition of composite fields into components
- web-search and user-question decisions
- answer parsing and evidence merge
- lightweight reflection notes
- calculator-triggered follow-up for calculator-backed profiles

It does **not** own outer conversation persistence. It also does **not** write
directly to SQL tables.

## Where the planner fits

The outer conversation graph still has the same high-level flow:

```mermaid
flowchart TD
    route_if_needed[route_if_needed] --> planner_step[planner_step]
    planner_step --> persist[persist]
    persist --> end_node([END])
```

Once the router has enough information to select a business profile, the outer
graph hands control to the planner subgraph.

## Entry and resume

The planner is driven through `run_planner_step()` in
`src/venturescope/planner/__init__.py`.

There are two planner entry modes:

- bootstrap call
  - `idea` and `profile` are provided
  - `initial_state()` creates the first planner state
  - `graph.invoke(initial_state(...), config=config)` starts the planner thread
- resume call
  - the user is answering a prior planner question
  - `graph.invoke(Command(resume=user_message), config=config)` resumes the
    same planner thread

Planner state is namespaced in the checkpointer under:

```text
{conversation_id}:planner
```

via `planner_thread_id()`.

## State ownership

Planner state lives in `src/venturescope/planner/schema.py::State` and is
checkpointer-owned.

Important runtime fields include:

- `idea`
- `schema`
- `profile_name`
- `terminology`
- `critical_parameters`
- `static_field_acquisition`
- `dynamic_decompositions`
- `decision`
- `decision_origin`
- `normalized_target`
- `last_observation`
- `last_user_answer`
- `notes`
- `attempts`
- `calculation_attempts`
- `last_calculation_status`
- `last_calculation_errors`
- `iterations`
- `status`

`PlannerState` is the Pydantic mirror used for serializer registration and for
backward-compatible state round-tripping.

The planner does not write directly to SQL. After each outer turn,
`ConversationManager` persists messages and schema snapshots in the `public`
schema, while LangGraph persists planner runtime state in the planner thread.

## What the outer caller gets back

`run_planner_step()` returns `PlannerStepResult`, which includes:

- `new_schema`
- `question_text`
- `suggested_answers`
- `target_field`
- `finalized`
- `aborted`
- `soft_extraction_retry`
- `dynamic_decompositions`
- `recent_search_findings`
- `turn_searches`

The outer layer uses this to render planner questions, soft retry notices, and
search traces in the UI.

## Current planner graph

The planner subgraph is built in `src/venturescope/planner/agent.py`.

```mermaid
flowchart TD
    planner_start([START]) --> tick[tick]
    tick -->|decision = finish| finish[finish]
    tick -->|otherwise| bootstrap_gate[bootstrap_gate]

    bootstrap_gate -->|region or currency missing| ask_user[ask_user / interrupt]
    bootstrap_gate -->|both confirmed| prepare_context[prepare_context]

    prepare_context -->|decision already finish| finish
    prepare_context -->|otherwise| acquisition_gate[acquisition_gate]

    acquisition_gate -->|deterministic decision set| decision_policy[decision_policy]
    acquisition_gate -->|no deterministic decision| llm_plan[llm_plan]

    llm_plan --> decision_policy

    decision_policy -->|search| search[search]
    decision_policy -->|ask_user| ask_user
    decision_policy -->|reflect| reflect[reflect]
    decision_policy -->|calculate| calculate[calculate]
    decision_policy -->|finish| finish

    search -->|last_observation present| observe[observe]
    search -->|no hits or backend failure| tick

    observe --> tick
    calculate --> tick
    ask_user --> observe_user[observe_user]
    observe_user --> tick
    reflect --> tick
    finish --> planner_end([END])
```

Two details matter here:

- the Python function name is still `plan_node`, but in the graph it is mounted
  as `llm_plan`
- `dispatch()` is now a pure edge function that only returns the next action

## Runtime loop, step by step

### 1. `tick`

`tick_node()` is the single iteration-accounting site.

It:

- resets `decision_origin` to `None`
- increments `iterations`
- emits the per-step UI event `🧠 planning step {iters}`
- turns pre-aborted state into a `finish` decision with `status="aborted"`
- turns iteration overflow into a `finish` decision when `iters > max_iters`
- clears any stale `decision` before the next cycle continues

If `tick` produces a `finish` decision immediately, the graph routes straight to
`finish`. Otherwise it routes to `bootstrap_gate`.

### 2. `bootstrap_gate`

This node asks the two mandatory bootstrap questions before the planner does
anything else:

- `core.region`
- `core.currency`

Behavior:

- if region is missing and region retries are below the cap, it creates an
  `ask_user` decision for `core.region`
- otherwise, if currency is missing and currency retries are below the cap, it
  creates an `ask_user` decision for `core.currency`
- otherwise it leaves `decision` unset and routes forward

Region and currency are parsed specially in `observe_user_node()`:

- region answers update both `idea.location` and `schema.core.region`
- currency answers are parsed into ISO currency codes and update both
  `idea.currency` and `schema.core.currency`

### 3. `prepare_context`

`prepare_context_node()` is the extracted schema-preparation phase.

It:

- reuses or creates dynamic decompositions for composite fields
- proactively decomposes `requires-components` paths so the planner does not ask
  for an aggregate before it has components
- rebuilds dynamic recipes
- calls `compose_ready_fields()` to promote component-backed values into the
  main schema when possible
- writes the updated `schema` and `dynamic_decompositions` back into state

The route has a `finish` branch, but in normal current flow this phase only
prepares context and then advances to `acquisition_gate`.

### 4. `acquisition_gate`

This is the deterministic pre-LLM decision phase.

It can produce a decision without calling the planner LLM.

Current deterministic behaviors include:

- aborting when calculation attempts hit the configured cap and the calculator
  is still blocked or failing
- finishing when the calculator-backed profile already has a current successful
  calculation result
- selecting the next acquisition task when the calculator is blocked and the
  planner knows which missing input to pursue
- lazily generating a dynamic decomposition for a blocked field when no recipe
  exists yet
- auto-finishing when all raw inputs are collected and there are no open
  acquisition tasks

If a deterministic decision is produced:

- `decision` is set
- `decision_origin = "deterministic"`
- control routes directly to `decision_policy`

If no deterministic decision is produced, control routes to `llm_plan`.

### 5. `llm_plan`

`plan_node()` is now the focused LLM-planning phase.

It builds the planner prompt from:

- `idea`
- current `schema`
- `attempts`
- `notes`
- `iterations` and `max_iters`
- field-source labels derived from acquisition metadata
- current missing actionable fields and acquisition tasks
- profile terminology and critical parameters
- calculator status and calculation errors
- composite field paths

Then it calls:

```python
_llm().structured(..., schema=PlannerDecision, temperature=0.0)
```

Outcomes:

- success
  - `decision` is set from structured output
  - `decision_origin = "llm"`
- structured-output failure (`LLMInvalidOutputError`, `LLMTimeoutError`,
  `LLMError`, `ValidationError`, `ValueError`)
  - `decision = finish`
  - `decision_origin = "llm_error"`

If the LLM targets a composite field that still has no decomposition,
`llm_plan` lazily generates one before handing off to policy.

### 6. `decision_policy`

This is the post-decision rewrite layer.

It reads both `decision` and `decision_origin`.

For LLM-origin decisions it can:

- redirect an aggregate-field question/search into a component-aware path when
  the field is derived from components
- force `search` before `ask_user` for fields whose source preference begins
  with `WEB`

For deterministic and LLM-origin decisions it applies retry caps:

- duplicate or over-cap `search` attempts are rewritten away from endless loops
- over-cap `ask_user` attempts are rewritten to `finish` and then passed through
  calculation policy where applicable

Calculator policy behavior:

- deterministic acquisition decisions are already calculator-adjusted inside the
  deterministic path
- LLM-origin `finish` can be promoted to `calculate` when the calculator should
  still run
- a blocked calculator can turn `finish` into `reflect`
- `llm_error` decisions skip normalization, retry rewriting, and calculator
  promotion

`decision_policy` also writes `normalized_target`, which is used only for
attempt tracking in later action nodes.

### 7. `dispatch`

`dispatch()` is pure.

It only returns:

- `search`
- `ask_user`
- `reflect`
- `calculate`
- `finish`

based on `state["decision"].action`.

It does not mutate state.

## Search behavior today

Search is no longer stubbed.

The planner supports multiple backends via `_search()` and `SearchProtocol`.
Current backends include:

- `lightpanda`
- `brave`
- `serper`
- `firecrawl`
- `gemini`
- deprecated alias: `google_adk` -> `gemini`

Fallback behavior still matters:

- auth/config failures can fall back to another backend or to `NoopSearch`
- `NoopSearch.search()` raises `NotImplementedError("search not configured")`
- backend failures or empty hit sets are recorded as `no_data` search attempts
  and route back to `tick`

`search_node()` also:

- refines the original query via `refine_search_query()`
- emits UI search-status events
- stores a `SearchResult` in `last_observation` when hits exist
- records failed search attempts under `normalized_target` when present

## Observe behavior

When a search produced hits, `observe_node()`:

- prompts the LLM for structured `FieldEvidence`
- uses field docs and component context in the observer prompt
- collects user-friendly source URLs from hits / grounding URLs
- passes the result through `_merge_evidence_into_state()`

If the observer parse fails, the attempt is recorded as `no_data` and the
planner continues.

## Ask-user behavior

`ask_user_node()` raises the planner interrupt.

Interrupt payload includes:

- `field`
- optional `component`
- `question`
- `reasoning`
- `suggested_answers`

Special case: some U+ref fields get a benchmark search attached before the
question is shown. For those fields, the planner may append:

- a short `Market reference:` hint
- `Sources:` with user-friendly URLs

That benchmark path is disabled in fake-LLM mode.

## Observe-user behavior

When a user answers a planner question, `observe_user_node()` resumes the graph.

Special cases:

- region answer -> `_handle_region_answer()`
- currency answer -> `_handle_currency_answer()`

Otherwise it:

- builds an observer prompt for the user answer
- tries a multi-component parse first for composite fields when the answer looks
  like it may contain several component values
- falls back to a single `FieldEvidence` parse when needed
- merges accepted evidence into the schema

## Validation and merge behavior

`_merge_evidence_into_state()` is the main validation gate.

It rejects evidence when:

- confidence is `low`
- the value implies a foreign currency for a monetary field
- `core.opex_rent_utilities_monthly` is implausibly large relative to capex
- schema merge fails

Accepted evidence is merged through:

- `merge_evidence()` for direct fields
- `merge_component_evidence()` for component-backed fields

Each attempt is recorded with:

- iteration
- action
- target field / target component
- query or question
- outcome
- note
- source URLs

## Reflection behavior

`reflect_node()` is still lightweight.

It:

- asks the LLM for a short reflection note
- appends the note to `state["notes"]`
- records a global reflection attempt

Those notes are fed back into future planner prompts.

## Calculator behavior

`calculate_node()` currently supports only the `subscription_recurring` profile.

Behavior:

- increments `calculation_attempts`
- aborts on calculation-attempt overflow
- aborts if the selected profile has no calculator
- validates `BusinessDocument` and runs
  `calculate_subscription_recurring()`
- writes updated schema plus:
  - `last_calculation_status`
  - `last_calculation_errors`

This calculator state is then used by `acquisition_gate` and `decision_policy`
to determine whether the planner should ask for more raw inputs, reflect, run
the calculator again, or finish.

## Finish and abort behavior

`finish_node()` returns:

- `status="aborted"` if state is already aborted
- `status="aborted"` if iterations are at or beyond `max_iters` and there are
  still missing actionable fields or open acquisition tasks
- otherwise `status="done"`

At the outer layer, `run_planner_step()` converts this into:

- `finalized=True` when planner status is `done`
- `aborted=True` when planner status is `aborted`

## Soft retry behavior

`run_planner_step()` sets `soft_extraction_retry=True` when:

- the planner asks again for the same `target_field`
- and the immediately preceding attempt for that field or component ended with
  `no_data` or `low_confidence`

For component questions it checks the exact component bucket first, not just the
whole field.

## Search findings surfaced to the UI

The planner now exposes two search views through `PlannerStepResult`:

- `recent_search_findings`
  - recent searches for the field currently being asked about
- `turn_searches`
  - all search attempts generated during the current outer planner step

These are built from the attempt log, not from a separate search-history store.

## Configuration

Planner configuration is isolated in `src/venturescope/planner/config.py`.

Current defaults:

- `llm_model = "gpt-5.4"`
- `llm_timeout_s = 30.0`
- `max_iters = 50`
- `max_attempts_per_field = 3`
- `max_calculation_attempts = 5`
- `checkpointer = "postgres"`
- `search_backend = "lightpanda"`
- `search_top_k = 5`
- `search_fetch_timeout_s = 20.0`
- `search_adk_crawl = false`
- `search_adk_model = "gemini-2.5-flash"`

The planner LLM is built through `build_llm()` with planner-local overrides,
not by directly constructing a planner-specific OpenAI client.

## Persistence model

The planner itself does not write SQL rows.

Persistence split:

- planner runtime state -> LangGraph checkpointer under
  `{conversation_id}:planner`
- outer runtime state -> LangGraph checkpointer under `conversation_id`
- user-visible messages and schema snapshots -> `ConversationManager` in the
  `public` schema

`decision_origin` is runtime state only. It is visible to the checkpointer but
is not persisted into product-facing SQL tables.

## Current limitations

The planner is materially stronger than the pre-refactor version, but it still
has clear constraints:

1. search quality depends on the configured backend and credentials
2. `subscription_recurring` is still the only calculator-backed profile
3. validation remains intentionally narrow and field-specific
4. benchmark enrichment exists only for a small set of U+ref fields
5. completion still depends on planner-loop rules and iteration / retry caps,
   not on a separate downstream completeness policy

## Main file references

- outer orchestration: `src/venturescope/conversation/graph.py`
- outer persistence: `src/venturescope/conversation/manager.py`
- planner entrypoint: `src/venturescope/planner/__init__.py`
- planner graph and nodes: `src/venturescope/planner/agent.py`
- planner state models: `src/venturescope/planner/schema.py`
- schema merge helpers: `src/venturescope/planner/schema_adapter.py`
- planner prompts: `src/venturescope/planner/prompts.py`
- planner config: `src/venturescope/planner/config.py`
- planner graph references: `docs/planner-graph-ref/current-graph.md` and
  `docs/planner-graph-ref/new-graph.md`
