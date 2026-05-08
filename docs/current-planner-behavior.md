# Current Planner Behavior

This document describes how the planner works today in the current codebase. It is intentionally runtime-focused: it explains what happens during a real conversation, which component owns each step, and which limitations still exist.

## Purpose

The planner is the part of the system that collects raw business inputs into `BusinessSchema` after the router has identified a business profile. It owns iterative field selection, user questioning, extraction of answers into schema fields, lightweight reflection, and stop conditions.

The planner does **not** compute derived business metrics such as margin, breakeven, or payback. It only fills raw inputs.

## Where the planner fits

The outer conversation graph is defined in `src/venturescope/conversation/graph.py` and has a simple shape:

```text
route_if_needed
  -> planner_step
  -> persist
  -> END
```

The router runs first. Once a profile is detected, the outer graph hands control to the planner subgraph.

## State ownership

There are two checkpointed threads per conversation:

- outer conversation thread: `thread_id = str(conversation_id)`
- planner thread: `thread_id = f"{conversation_id}:planner"`

The planner thread id is produced by `planner_thread_id()` in `src/venturescope/planner/__init__.py`.

### Outer graph state

The outer `ConversationState` in `src/venturescope/conversation/state.py` stores user-visible orchestration state such as:

- `detected_profile`
- `prior_schema`
- `assistant_reply`
- `suggested_answers`
- `business_idea`
- `planner_initialized`
- `planner_target_field`

### Planner state

The planner state in `src/venturescope/planner/schema.py` stores planner-local runtime state such as:

- `idea`
- `schema`
- `profile_name`
- `terminology`
- `critical_parameters`
- `decision`
- `last_observation`
- `last_user_answer`
- `notes`
- `attempts`
- `iterations`
- `status`

The planner owns this iterative state. SQL persistence is still handled outside the planner by `ConversationManager` in `src/venturescope/conversation/manager.py`, which writes messages and schema snapshots to the `public` schema.

## Bootstrap flow

When the router detects a profile, `route_if_needed()` builds a `BusinessIdea` from the accumulated user transcript and app defaults. That `BusinessIdea` is stored in outer state as `business_idea`.

On the first planner turn:

- `planner_initialized` is `False`
- `planner_step()` loads the selected profile JSON
- `run_planner_step()` is called with `idea`, `profile`, and `prior_schema=None`
- the planner creates its own initial state via `initial_state()` in `src/venturescope/planner/agent.py`

On later turns:

- `planner_initialized` is already `True`
- `run_planner_step()` resumes the planner thread with `Command(resume=user_message)`
- the outer graph passes `previous_target_field` so the planner can detect soft retries

## Planner graph shape

The planner subgraph is built in `src/venturescope/planner/agent.py` and has this shape:

```text
plan
  -> search
  -> observe
  -> ask_user
  -> observe_user
  -> reflect
  -> finish
```

More precisely:

```text
START -> plan
plan -> search | reflect | ask_user | finish
search -> observe -> plan
ask_user -> observe_user -> plan
reflect -> plan
finish -> END
```

## What `plan_node()` does

`plan_node()` is the planner's decision-maker.

It:

1. increments the planner iteration count
2. stops early if `max_iters` is exceeded
3. checks whether the schema is already complete enough to finish
4. builds the planner prompt from:
   - the `BusinessIdea`
   - the current schema
   - attempt history
   - planner notes
   - profile terminology
   - critical parameters
5. asks the planner LLM for a structured `PlannerDecision`

The structured decision can be one of:

- `search`
- `reflect`
- `ask_user`
- `finish`

## Current action bias

Today the planner prompt explicitly biases the model toward `ask_user` because search is not wired yet.

In `src/venturescope/planner/prompts.py`, the prompt tells the model:

- web search is currently unavailable
- treat `source='web'` fields as effectively `either`
- prefer `ask_user`
- ask mainly open-ended questions
- keep `suggested_answers` usually empty

This means the current planner behavior is mostly a user-interview loop rather than a search-driven research loop.

## Field source heuristic

The planner does not rely only on profile JSON to decide how to gather a field. It also uses `field_source()` from `src/venturescope/planner/schema_adapter.py`.

Current heuristic:

- `core.opex_*`, `core.capex_*`, and `core.founding_capital` -> `either`
- paths containing `price_per_unit`, `variable_cost_per_unit`, `units_per_month_initial`, or `acquisition_cost_per_customer` -> `web`
- everything else -> `user`

Because search is stubbed, even many nominally `web` fields end up being asked from the user.

## Ask-user behavior

When the planner decides `ask_user`:

1. `ask_user_node()` packages an interrupt payload with:
   - `field`
   - `question`
   - `reasoning`
   - `suggested_answers`
2. the outer wrapper in `run_planner_step()` extracts that interrupt payload
3. `PlannerStepResult` returns:
   - `question_text`
   - `suggested_answers`
   - `target_field`
4. the outer conversation graph writes those into outer state
5. the Streamlit app renders the question and any suggestion chips

The current prompt now tells the planner to prefer open-ended questions over multiple-choice wording. Suggested answers are optional, not required.

## How user answers are parsed

When the user replies to a planner question, the planner resumes and runs `observe_user_node()`.

That node:

1. builds a prompt with the target field, field documentation, and raw user answer
2. asks the planner LLM for a structured `FieldEvidence`
3. passes that evidence into `_merge_evidence_into_state()`

### Important current behavior

`FieldEvidence.value` now supports both:

- numeric values (`int` or `float`)
- textual values (`str`)

This is important because the planner can target both numeric fields such as:

- `revenue_streams[0].price_per_unit`
- `core.opex_rent_utilities_monthly`

and textual fields such as:

- `core.region`
- `core.currency`
- `revenue_streams[0].name`
- `revenue_streams[0].unit_name`

The user-answer prompt in `src/venturescope/planner/prompts.py` now explicitly tells the model to:

- return numeric values for numeric fields
- return short normalized strings for textual or categorical fields

## Validation and merge behavior

`_merge_evidence_into_state()` in `src/venturescope/planner/agent.py` performs lightweight validation before updating the schema.

Current checks:

- reject low-confidence evidence
- reject numeric zero as no data
- reject obvious foreign-currency evidence for monetary fields
- reject implausibly large `core.opex_rent_utilities_monthly` relative to capex

After validation, the planner calls `merge_evidence()` in `src/venturescope/planner/schema_adapter.py`, which:

- locates the dotted schema path
- updates the target `Parameter[...]`
- maps planner confidence labels to numeric confidence values
- marks status as `FOUND` or `FOUND_LOW_CONFIDENCE`
- validates the full `BusinessSchema` after the merge

If merge fails, the attempt is recorded as `no_data` and the planner stays on the same overall task.

## Soft retry behavior

The user-facing message:

```text
I couldn't fully parse that — let's try again.
```

comes from `SOFT_NOTICE_PREFIX` in `src/venturescope/conversation/graph.py`.

It is shown only when all of the following are true:

1. the planner asks for the same `target_field` again
2. the immediately preceding attempt for that field ended as `no_data` or `low_confidence`

This logic lives in `run_planner_step()` in `src/venturescope/planner/__init__.py`.

In other words, the soft retry banner is not a generic failure. It means the planner did not manage to turn the previous answer into valid schema evidence for the same field.

## Search behavior today

Search is intentionally not available yet.

`search_node()` in `src/venturescope/planner/agent.py` currently raises:

```python
NotImplementedError("planner search not yet wired")
```

So while the planner schema and prompt still support the `search` action conceptually, the real runtime path is currently optimized around `ask_user`.

## Reflection behavior

The planner can choose `reflect`, which calls `reflect_node()`.

Reflection is lightweight and stores plain-text notes in planner state. Those notes are fed back into future planning prompts so the planner can adjust strategy across iterations.

## Finish and abort behavior

The planner can terminate in two ways:

### Finish

`finish_node()` returns `status="done"` when the planner decides it has gathered enough input.

The outer graph then:

- marks the conversation as `finalized`
- composes a user-facing summary from the collected schema

### Abort

If the planner reaches `max_iters` and still has missing fields, `finish_node()` returns `status="aborted"`.

The outer graph then marks the conversation as failed and replies with:

```text
I couldn't gather enough information to complete the analysis.
```

## Configuration

Planner configuration is isolated in `src/venturescope/planner/config.py`.

Current defaults:

- `llm_model = "gpt-5.4"`
- `llm_timeout_s = 30.0`
- `max_iters = 50`
- `max_attempts_per_field = 3`
- `checkpointer = "postgres"`

This isolation is deliberate: planner model selection is not supposed to follow the app-wide general LLM setting.

## LLM client selection

The planner uses `_llm()` in `src/venturescope/planner/agent.py`.

- if `VENTURESCOPE_FAKE_LLM=1`, it uses `FakeLLMClient.from_env()`
- otherwise it uses `OpenAIClient` configured with planner-local settings

That means prompt-only behavior changes are meaningful only on the real planner model path. The runtime fake can still impose hardcoded behavior for some flows.

## What gets persisted

The planner does not write directly to SQL tables.

Instead, after each outer turn:

- `ConversationManager` appends the assistant message to `public.messages`
- if the schema changed, it writes a new row to `public.schema_snapshots`
- the checkpointer persists outer graph state under `thread_id=str(conversation_id)`
- the checkpointer persists planner state under `thread_id=f"{conversation_id}:planner"`

This split keeps runtime control flow in LangGraph while preserving durable message and snapshot history in the `public` schema.

## Current limitations

The planner works, but its current behavior has important limits:

1. **Search is still stubbed.** The planner can conceptually decide to search, but runtime search is not wired.
2. **The planner is mostly interview-driven.** Because search is unavailable, missing fields are mostly collected from the user.
3. **Validation is intentionally narrow.** Current sanity checks cover only a small number of failure modes.
4. **Suggested answers are best-effort.** The planner may emit them, but the prompt now biases toward open-ended questions.
5. **Finalization still depends on planner decisions and iteration limits.** There is no separate downstream completeness policy outside the current planner loop.

## Main file references

- outer orchestration: `src/venturescope/conversation/graph.py`
- outer state: `src/venturescope/conversation/state.py`
- turn persistence: `src/venturescope/conversation/manager.py`
- planner graph and node logic: `src/venturescope/planner/agent.py`
- planner runtime wrapper: `src/venturescope/planner/__init__.py`
- planner state models: `src/venturescope/planner/schema.py`
- schema merge helpers: `src/venturescope/planner/schema_adapter.py`
- planner prompts: `src/venturescope/planner/prompts.py`
- planner config: `src/venturescope/planner/config.py`
- architecture decision: `docs/adr/0002-planner-subgraph.md`
