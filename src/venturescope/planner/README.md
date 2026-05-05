# planner

The `planner` module is a specialized subgraph that handles iterative business idea exploration, structured field extraction, and verification.

## Purpose

It takes a `BusinessIdea` and a profile definition, then iteratively:
1. Searches for evidence (currently stubbed).
2. Proposes values for schema fields.
3. Decides whether to ask the user for missing info or continue internal analysis.
4. Updates the structured `BusinessSchema`.

## Public Surface

- `build_planner_graph(checkpointer)`: Constructs the LangGraph subgraph.
- `run_planner_step(...)`: Orchestration helper for driving one outer turn of the planner.
- `planner_thread_id(conversation_id)`: Utility for namespacing planner state in the checkpointer as `{conversation_id}:planner`.
- `BusinessIdea`: Pydantic model for the initial problem statement and context.
- `PlannerDecision`: Record of agent reasoning and next-step choice.
- `FieldEvidence`: Traceable evidence linked to specific schema fields.
- `PlannerStepResult`: Return type of `run_planner_step` containing the new schema and potential user questions.

## Configuration

The planner uses isolated configuration via `PlannerSettings` / `get_planner_settings()` in `config.py`. 

- `llm_model`: Default is `"gpt-5.4"`.
- `llm_timeout_s`: Default is `30.0`.
- `max_iters`: Maximum internal agent iterations (default `12`).
- `max_attempts_per_field`: Maximum retries for a single field before moving on (default `3`).

**Guardrail:** The planner must not use the application-wide core model settings or the generic LLM constructor. It manages its own model selection and client lifecycle to ensure specialized behavior.

## State Ownership

Planner state is strictly checkpointer-owned. It uses a namespaced `thread_id` to separate internal planning history from the outer conversation history. 

- **State Persistence:** The planner state includes `attempts`, `decisions`, and `search_results`.
- **Schema Updates:** The resulting schema is passed back to the outer conversation graph after each step.

## Search Status

Currently, the planner uses `NoopSearch` which raises `NotImplementedError` if called. 

- **Extension Point:** To enable active search, implement `SearchProtocol` and inject the implementation into the planner graph nodes.
- **Location:** `src/venturescope/planner/search.py`.

## Patterns & Constraints

- **One Task at a Time:** The planner focuses on one field or sub-task per iteration.
- **No Legacy Loops:** It replaces the old question-loop and extractor logic from the main conversation graph.
- **Deterministic Verification:** Extraction results are validated against the `BusinessSchema` Pydantic models.
