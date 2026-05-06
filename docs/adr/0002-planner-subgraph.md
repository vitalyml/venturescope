# ADR 0002: Planner Subgraph Integration

## Status
Accepted

## Context
The initial conversation graph handled profile detection, data extraction, and question generation in a single linear sequence. This approach became difficult to maintain as the logic for "evidence gathering" and "iterative extraction" grew. Specifically, the extraction logic needed to support multiple internal agent steps (search, propose, verify) without polluting the main conversation history or state.

## Decision
We have introduced a nested "planner" subgraph to own the iterative extraction and research lifecycle.

1. **Isolation:** The planner operates on its own state and uses a namespaced `thread_id` (`{conversation_id}:planner`) in the checkpointer.
2. **Simplified Outer Graph:** The main conversation graph now has a linear shape: `route_if_needed -> planner_step -> persist`.
3. **Dedicated Configuration:** The planner uses `PlannerSettings` for its model and iteration limits, isolating it from application-wide LLM settings.
4. **State Synchronization:** The outer graph passes the current `BusinessIdea` and `prior_schema` to the planner, and the planner returns a `PlannerStepResult` containing the updated schema and any user-facing questions.

## Consequences
- **Namespaced Checkpoints:** The checkpointer now stores two threads per conversation.
- **Improved Testing:** The planner can be tested in isolation with specialized "planner-only" test cases.
- **Extensibility:** Adding search tools or verification logic no longer requires changing the main conversation orchestration.
- **Explicit State:** Initialization flags (`planner_initialized`) in the outer state track when the planner subgraph has been bootstrapped for a given profile.
