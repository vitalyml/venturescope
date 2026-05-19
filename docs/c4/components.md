# VentureScope — component view

PlantUML source: [`components.puml`](./components.puml)

![VentureScope component view](./rendered/components.svg)

## Why this component split

- `ConversationManager` remains the transactional seam between Streamlit UI concerns and workflow execution.
- The outer graph is kept separate from the planner because the planner has its own checkpointed thread, interrupt/resume semantics, and internal decision loop.
- The router adapter is separate from the router subsystem because the adapter adds conversation-specific confirmation and fixed-profile behavior.
- The contract layer is now important enough to model explicitly: `BusinessDocument` is the shared architecture boundary across planner, calculator, UI, and snapshots.
- The calculator is modeled explicitly because it is now a first-class user surface in the app, not just an internal helper.

## Important current-codebase nuances

- `src/venturescope/extraction/` still exists, but the main user-facing collection loop is planner-driven rather than extractor-driven.
- The planner can ask region and reporting-currency gating questions before broader business-parameter collection.
- Router scoring is derived from agent tool output (`profile_scores`) and normalized to percent distributions. The current code does not use classifier logprobs.
- The planner may use external web search backends when configured, but it can also fall back to `NoopSearch` or fake/no-op paths.
- Subscription calculations are deterministic and can be triggered from planner code or run manually from the calculator tab against the latest snapshot.
