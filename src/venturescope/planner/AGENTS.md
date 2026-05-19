# PLANNER MODULE KNOWLEDGE

## OVERVIEW

`planner/` is a nested LangGraph subgraph for iterative field extraction, evidence validation, user-question interrupts, and schema updates.

## STRUCTURE

```text
planner/
- agent.py: graph nodes, evidence validation, graph construction
- runner.py: run_planner_step bridge used by conversation graph
- schema.py: BusinessIdea, FieldEvidence, PlannerDecision, State
- schema_adapter.py: profile-backed empty schema and merge helpers
- prompts.py: planner/observer/reflector prompts
- config.py: PlannerSettings; isolated from app Settings
- search.py: SearchProtocol + NoopSearch extension point
- README.md: narrative module overview
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Change graph flow | `agent.py` | Nodes: plan, search, observe, ask_user, observe_user, reflect, finish. |
| Change outer integration | `runner.py`, `conversation/graph.py` | Preserve namespaced planner `thread_id`. |
| Change planner state | `schema.py` | Serializer-visible Pydantic mirror is `PlannerState`. |
| Change field merge | `schema_adapter.py`, `agent.py` | Merge validates full `BusinessSchema`. |
| Change LLM decisions | `prompts.py`, `agent.py` | Structured outputs are `PlannerDecision` and `FieldEvidence`. |
| Enable search | `search.py`, `agent.py` | Implementation of `SearchProtocol` (e.g. `GeminiBackedSearch`); include location/currency in queries. |

## SEARCH BACKENDS

- `GeminiBackedSearch`: Gemini grounded search backend mediated by `LLMClient`.
  - All LLM calls (grounding, extraction) route through `LLMClient` (typically `LoggingLLMClient` wrapping `GeminiClient`).
  - `GeminiClient` is lazy-imported to avoid requiring `google-genai` when unused.
  - Supports optional `crawl` behavior (per-URL extraction after grounding).
  - Fallback: returns `NoopSearch` if `GeminiUnavailableError` occurs during build.
  - Legacy alias (deprecated): The legacy name for `gemini` backend triggers a one-shot `DeprecationWarning`.
  - Configuration: `VENTURESCOPE_PLANNER_SEARCH_BACKEND=gemini`, `VENTURESCOPE_PLANNER_SEARCH_ADK_MODEL`, `VENTURESCOPE_PLANNER_SEARCH_ADK_CRAWL`.

- `NoopSearch`: Fallback when no backend is configured or the selected one is unusable.

## STATE AND THREADS

- Planner state is checkpointer-owned and separate from the outer conversation state.
- Planner thread ID is `f"{conversation_id}:planner"`; main conversation uses plain `conversation_id`.
- Outer graph synchronizes only `BusinessIdea`, prior schema, updated schema, suggested answers, target field, and status.
- Attempts are tracked per target field with action, outcome, query/question, and note.

## PLANNER RULES

- `PlannerSettings` is dedicated: default model `gpt-5.4`, timeout `30.0`, `max_iters=50`, `max_attempts_per_field=3`.
- Do not reuse application-wide model settings or generic constructors unless the dedicated planner config changes.
- Focus on one field/sub-task per iteration.
- Search is currently unavailable through `NoopSearch`; do not let planner choose live search unless a real `SearchProtocol` exists.
- Monetary evidence must match the idea currency; foreign symbols/codes are rejected for monetary leaf paths.
- Helper functions in `search.py` (e.g., `_resolve_grounding_hit_url`, `_filter_anti_info_hits`, `_promote_synthesis_url`) must be preserved as they implement critical post-processing for grounded hits.
- Reject `core.opex_rent_utilities_monthly` values that exceed `10x` `core.capex_initial`.
- `PlannerDecision` requires `target_field` for `search` and `ask_user` actions.
- `ask_user` interrupts with field, question, reasoning, and optional suggested answers.

## ANTI-PATTERNS

- Do not import Google AI SDKs (e.g., `adk` or `genai`) directly from planner modules; use `LLMClient` via `_build_gemini_search_llm()`.
- Do not store planner iteration history in SQL tables or outer `Conversation` rows.
- Do not revive legacy question-loop/extractor ownership in `conversation/graph.py`.
- Do not merge low-confidence, currency-mismatched, or sanity-failed evidence into schema state.
- Do not write to `computed` metrics from planner extraction.
- Do not ask broad questions when a specific schema path can be targeted.

## TESTS

- `tests/planner/test_planner_agent.py` covers node decisions, evidence merge, confidence/currency/sanity rejection.
- `tests/planner/test_planner_runner.py` covers `run_planner_step`, restart safety, checkpointer persistence, soft retry.
- Planner tests use `FakeLLMClient` structured queues and real Postgres checkpointer fixtures where restart behavior matters.
