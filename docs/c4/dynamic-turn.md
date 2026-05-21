# VentureScope — dynamic view for one chat turn

PlantUML source: [`dynamic-turn.puml`](./dynamic-turn.puml)

![VentureScope dynamic view for one chat turn](./rendered/dynamic-turn.svg)

## Behavior emphasized here

- The UI uses a two-phase rerun so the disabled `st.chat_input` state is visible while the synchronous turn is executing.
- The manager persists the user message before workflow execution, short-circuits duplicate `client_message_id` submissions when possible, and persists the assistant reply afterward.
- The routing stage may produce:
  - a router clarification question,
  - a profile confirmation question,
  - an unresolved revenue-model reply,
  - or a resolved profile that unlocks planner work.
- Once a profile is detected, the outer graph does exactly one planner invocation per outer turn. The nested planner may internally loop before it either:
  - interrupts with a targeted user question,
  - finalizes with enough collected inputs,
  - runs a deterministic calculator,
  - or aborts after exhausting limits.
- When planner work needs web evidence, it calls the top-level search subagent rather than owning search implementation inline. The search subagent can reuse `public.search_cache`, call grounded search, fetch public pages, and return `FieldEvidence` plus telemetry.
- The sidebar Settings view can alter search runtime behavior for the active browser session by feeding a `SearchBudget` into `search_field()`.
- The planner thread is the only place where LangGraph `interrupt` / `Command(resume=...)` semantics are used. The outer graph remains a one-shot invoke-per-turn workflow.
- Public product data and graph runtime state share PostgreSQL, but they keep different ownership boundaries and schemas; `search_cache` lives in `public` with the product-side rows.
- Calculator execution in this flow is currently subscription-focused: non-`subscription_recurring` profiles can still route and collect data, but they do not yet have the same calculator path.
