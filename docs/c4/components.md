# VentureScope — component view

PlantUML source: [`components.puml`](./components.puml)

![VentureScope component view](./rendered/components.svg)

## Why this component split

- `ConversationManager` remains the transactional seam between Streamlit UI concerns and workflow execution.
- The outer graph is kept separate from the planner because the planner has its own checkpointed thread, interrupt/resume semantics, and internal decision loop.
- The router adapter is separate from the router subsystem because the adapter adds conversation-specific confirmation and fixed-profile behavior.
- The search subagent is modeled explicitly because search now lives in top-level `src/venturescope/search/`, not inside `planner/`, and it has its own cache and model flow.
- The contract layer is now important enough to model explicitly: `BusinessDocument` is the shared architecture boundary across planner, calculator, UI, and snapshots.
- The calculator UI is split from the deterministic calculator because one renders a user surface while the other implements pure financial logic.

## Important current-codebase nuances

- `src/venturescope/extraction/` still exists, but the main user-facing collection loop is planner-driven rather than extractor-driven.
- The planner can ask region and reporting-currency gating questions before broader business-parameter collection.
- Router scoring is derived from agent tool output (`profile_scores`) and normalized to percent distributions. The current code does not use classifier logprobs.
- Planner-driven web evidence collection now goes through `search_field()` in `src/venturescope/search/`, which performs grounded search, page fetch/extraction, map-reduce synthesis, and `search_cache` reuse.
- The sidebar Settings view writes search overrides into `st.session_state`, and planner nodes pass them to the search subagent as `SearchBudget`.
- Subscription calculations are deterministic and can be triggered from planner code or run manually from the calculator tab against the latest snapshot; that calculator surface is currently end-to-end for `subscription_recurring`.
