# New Planner Graph (post-refactor)

This document describes the refactored planner subgraph topology built by
`_build_state_graph()` in `src/venturescope/planner/agent.py` and driven by
`run_planner_step()` in `src/venturescope/planner/__init__.py`.

The pre-refactor reference lives in `current-graph.md` and **must not** be
modified. This file is the source of truth for the topology after Stage 7 of
the planner-graph refactor.

## Target topology

```
START → tick → bootstrap_gate → {ask_user | prepare_context}
prepare_context → {finish | acquisition_gate}
acquisition_gate → {decision_policy | llm_plan}
llm_plan → decision_policy
decision_policy → dispatch → {search | ask_user | reflect | calculate | finish}
search → {observe | tick}
observe → tick
calculate → tick
ask_user → observe_user → tick
reflect → tick
finish → END
```

## Mermaid graph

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

## Node role table

| Node | Responsibility | Reads | Writes | Emits events |
|---|---|---|---|---|
| `tick` | Increment iteration counter; emit per-iteration progress event; clear stale `decision` and reset `decision_origin`; handle iteration / max-iters / aborted early exits via `_enter_iteration`. | `iterations`, `status`, `attempts`, `notes` | `iterations`, `decision` (cleared or `finish` on early exit), `decision_origin` (reset to `None`), `notes` (on abort/max-iters) | YES (iteration progress; abort/max-iters terminal events) |
| `bootstrap_gate` | If `core.region` is missing and retries not exhausted, set a deterministic region `ask_user` decision; otherwise if `core.currency` is missing and retries not exhausted, set a deterministic currency `ask_user` decision. | `schema`, `attempts`, `idea` | `decision` (set when a bootstrap question is needed) | NO |
| `prepare_context` | Apply proactive decompositions, build dynamic recipes, compose ready component-backed fields into the planner schema. Semantics-identical to the schema-prep prefix of the legacy `plan_node`. | `schema`, `dynamic_decompositions`, `static_field_acquisition`, `attempts` | `schema`, `dynamic_decompositions` | NO |
| `acquisition_gate` | Run deterministic acquisition logic (`_acquisition_decision`): finish-when-done, blocked-calculator routing, calculator-cap aborts, decomposition triggers, and selection of the next deterministic acquisition task. When a deterministic decision is produced, set `decision_origin = "deterministic"`. | `schema`, `dynamic_decompositions`, `static_field_acquisition`, `iterations`, `attempts`, `calculation_attempts`, `last_calculation_status`, `last_calculation_errors`, `notes` | `decision`, `decision_origin` (`"deterministic"` when a decision is produced), `attempts`, `dynamic_decompositions`, `notes` | YES (status emissions inherited from `_acquisition_decision`) |
| `llm_plan` | Build the planner prompt from the post-`prepare_context` state, call `_llm().structured(system, user, schema=PlannerDecision, temperature=0.0)`, set `decision_origin = "llm"` on success or `"llm_error"` on `LLMInvalidOutputError` / `LLMTimeoutError` / `LLMError` / `ValidationError` / `ValueError` (in the latter case the decision becomes `finish`). Lazily generates a decomposition when the LLM targets a `requires-components` field without an existing recipe. | `schema`, `dynamic_decompositions`, `static_field_acquisition`, `idea`, `attempts`, `notes`, `iterations`, `profile_name`, `terminology`, `critical_parameters`, `last_calculation_status`, `last_calculation_errors` | `decision`, `decision_origin` (`"llm"` or `"llm_error"`), `dynamic_decompositions` | NO |
| `decision_policy` | Apply post-decision policies in a single place: normalize LLM decisions (`_normalize_decision`), apply retry / search-cap / ask-cap policies (`_apply_retry_policy`), and apply calculator policy (`_apply_calculator_policy`). Origin-aware: only LLM decisions are normalized; deterministic decisions are passed through; `llm_error` decisions are not promoted to `calculate`. | `decision`, `decision_origin`, `schema`, `dynamic_decompositions`, `static_field_acquisition`, `attempts`, `iterations`, `last_calculation_status`, `last_calculation_errors`, `idea`, `notes` | `decision` (possibly rewritten), `attempts`, `notes`, `dynamic_decompositions` | YES (status/decision events emitted by underlying policy helpers) |
| `dispatch` | Pure edge function: return `decision.action` as the next routing key (one of `search`, `ask_user`, `reflect`, `calculate`, `finish`). No state mutation, no event emission. | `decision` | — | NO |
| `search` | Run the configured search backend, refine queries, and either populate `last_observation` or record a failed search attempt. | `decision`, `attempts`, `iterations`, `schema`, `idea` | `last_observation`, `attempts` | YES (search status events) |
| `observe` | Parse search results into `FieldEvidence`, validate (confidence, currency, sanity), and merge accepted values into the schema. | `last_observation`, `decision`, `schema`, `attempts`, `iterations`, `idea` | `schema`, `attempts`, `last_observation` (cleared), `notes` | YES (evidence accepted/rejected events) |
| `calculate` | Run the deterministic calculator for calculator-backed profiles (e.g. `subscription_recurring`); record blocked/aborted/done status and `computed.*` block. | `schema`, `profile_name`, `calculation_attempts`, `idea` | `schema` (`computed.*`), `calculation_attempts`, `last_calculation_status`, `last_calculation_errors` | YES (calculation status events) |
| `ask_user` | Raise a LangGraph `interrupt()` carrying `field`, optional `component`, `question`, `reasoning`, and `suggested_answers`. | `decision` | — (graph interrupt) | YES (question emitted to outer turn) |
| `observe_user` | Parse the resumed user answer, support multi-component extraction, validate it, and merge accepted values into the schema. | `last_user_answer`, `decision`, `schema`, `attempts`, `iterations`, `idea` | `schema`, `attempts`, `last_user_answer` (cleared), `notes` | YES (user-evidence accepted/rejected events) |
| `reflect` | Append a short reflection note to planner state. | `decision`, `notes` | `notes` | YES (reflection event) |
| `finish` | Return `status="done"` when the planner can stop cleanly, otherwise `status="aborted"` when iteration/attempt limits hit unresolved work. | `status`, `decision`, `notes` | `status` | YES (terminal status event) |

## `decision_origin` lifecycle

`State.decision_origin` is an additive runtime field that tags the provenance
of the current `decision` so `decision_policy` can apply origin-aware logic
without re-classifying the path that produced the decision.

| Stage | Node | Transition |
|---|---|---|
| reset | `tick` | `decision_origin → None` (both on normal entry and on early exit via `_enter_iteration`); `decision` is also cleared. |
| set (deterministic) | `acquisition_gate` | When `_acquisition_decision` returns an early-return with a non-`None` `decision`, `decision_origin → "deterministic"`. If no deterministic decision is produced, `decision_origin` remains `None`. |
| set (LLM) | `llm_plan` | On successful structured output: `decision_origin → "llm"`. On structured-output failure (`LLMInvalidOutputError` / `LLMTimeoutError` / `LLMError` / `ValidationError` / `ValueError`): the decision becomes a `finish` fallback and `decision_origin → "llm_error"`. |
| consume | `decision_policy` | Reads `decision_origin` to decide which policy layers apply: LLM-only normalization, retry/search/ask-cap policies (origin-agnostic), and calculator policy (skipped for `"llm_error"`; applied to `"llm"` and `"deterministic"` as appropriate). |
| persistence | — | `decision_origin` is checkpointer-visible runtime state only; it is **not** persisted to `public.conversations`, `public.messages`, `public.schema_snapshots`, or any SQL row. |

## `plan_node` compatibility note

- The Python function name remains `plan_node` in `src/venturescope/planner/agent.py`; it is the sole owner of the structured-output LLM call `_llm().structured(system, user, schema=PlannerDecision, temperature=0.0)`.
- In the graph topology the node is registered under the label `llm_plan`: `builder.add_node("llm_plan", plan_node)`.
- **No shim** was introduced: only one `def plan_node` exists, and its body still contains the LLM call. The function signature `(state: State) -> State` is unchanged.
- Verification: `grep -nE "^def plan_node" src/venturescope/planner/agent.py` returns exactly one match, and `grep -rn "import.*plan_node\b" src tests` continues to resolve to that function.

## State and event guardrails

- **Event parity**: all event titles and payload strings remain byte-identical to the Stage-0 parity fixtures captured under `tests/planner/fixtures/`. The refactor splits responsibilities across nodes but does not introduce, remove, or rename emitted events. `tests/planner/test_parity_snapshots.py` is the regression gate.
- **`dispatch` purity**: `dispatch(state)` is a pure router — it only reads `state["decision"]` and returns the action string. It performs no state mutation and emits no events. Enforced by `tests/planner/test_dispatch_purity.py` (AST check) and by direct routing tests in `tests/planner/test_planner_graph.py`.
- **Action node business logic unchanged**: `search`, `observe`, `calculate`, `ask_user`, `observe_user`, `reflect`, and `finish` retain their pre-refactor behavior. The only structural change permitted in this refactor is reading the normalized `target_field` / `target_component` from `decision` after `decision_policy` has run.
- **State ownership**: planner state remains checkpointer-owned and namespaced as `{conversation_id}:planner`. `decision_origin` is added to the checkpointer-visible state but never written to SQL.
- **No new external imports**: the refactor introduces no new dependencies. Google AI SDKs are still reached only through `LLMClient` via `src/venturescope/llm/`.

## Outer-turn entry and resume

Unchanged from the pre-refactor topology:

- bootstrap: `graph.invoke(initial_state(...), config=config)`
- resume after an interrupt: `graph.invoke(Command(resume=user_message), config=config)`
- planner checkpoint thread: `{conversation_id}:planner` via `planner_thread_id()`

## Source of truth

- graph construction: `src/venturescope/planner/agent.py::_build_state_graph`
- planner node implementations: `src/venturescope/planner/agent.py`
- outer planner step wrapper: `src/venturescope/planner/__init__.py`
