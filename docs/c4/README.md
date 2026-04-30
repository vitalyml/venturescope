# VentureScope C4 diagrams

This directory contains a small C4 model for VentureScope based on the current code in `src/venturescope/` and the architecture docs in `docs/conversation-manager-spec.md` and `docs/adr/adr-0001-langgraph-checkpointer-canonical-conversation-state.md`.

## Diagram set

- [System context](./system-context.md): who uses VentureScope and which external systems it depends on.
- [Container view](./container.md): the deployable/runtime building blocks inside VentureScope.
- [Component view](./components.md): the main internal components inside the Streamlit application container.
- [Dynamic view](./dynamic-turn.md): the runtime flow for one chat turn.

## Modeling notes

- The system boundary is the VentureScope product, not just the Python package.
- The container view models PostgreSQL as a single database container with two persistence domains: `public` for product data and `langgraph` for workflow runtime state.
- The component view expands the Streamlit application because that is where most of the project-specific logic lives.
- The diagrams use Mermaid C4 syntax to stay consistent with the existing Mermaid diagrams already used in `docs/conversation-manager-spec.md`.
