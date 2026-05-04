# VentureScope C4 diagrams

This root C4 set describes the architecture implemented on the current branch.
It reflects the Streamlit chat application, `ConversationManager`, the
LangGraph-backed conversation workflow, the conversation-side router adapter and
agentic router, and the split between `public` product data and `langgraph`
runtime state.

## Diagram set

- [System context](./system-context.md): who uses VentureScope and which
  external systems it depends on.
- [Container view](./container.md): the deployable/runtime building blocks
  inside VentureScope.
- [Component view](./components.md): the main internal components inside the
  Streamlit application container.
- [Dynamic view](./dynamic-turn.md): the runtime flow for one chat turn.

## Modeling notes

- This root set is the active model for the current branch. Subdirectories such
  as `planner-integration/`, `schema/`, and `yb-init/` are branch-specific
  snapshots, not part of the current architecture description.
- The system boundary is the VentureScope product, not just the Python package.
- The container view models PostgreSQL as a single database container with two
  persistence domains: `public` for product data and `langgraph` for workflow
  runtime state.
- The Streamlit process contains the UI, manager, LangGraph workflow, router
  adapter, router module, extraction logic, and LLM abstraction. These are
  components of one application container, not separate deployable services.
- The current branch uses the agentic router by default
  (`VENTURESCOPE_ROUTER=agentic`), but the same application can switch to
  `fixed:<profile>` for deterministic runs and targeted tests.
- The diagrams use Mermaid C4 syntax to stay consistent with the existing
  Mermaid diagrams already used in `docs/conversation-manager-spec.md`.
