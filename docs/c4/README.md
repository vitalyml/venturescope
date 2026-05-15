# VentureScope C4 diagrams

This C4 set describes the current VentureScope codebase on this branch.

It reflects a single Streamlit application that combines:

- chat UI and conversation history,
- `ConversationManager` turn orchestration,
- the outer LangGraph conversation workflow,
- the nested planner subgraph,
- the conversation-side router adapter plus standalone router module,
- the canonical `BusinessDocument` contract layer in `src/venturescope/contracts/`,
- deterministic financial calculators used both by the planner and by the calculator tab,
- PostgreSQL-backed product persistence in `public` and LangGraph checkpoint state in `langgraph`.

## Diagram set

- [System context](./system-context.md): users, external systems, and the VentureScope system boundary. PlantUML source: [`system-context.puml`](./system-context.puml)
- [Container view](./container.md): deployable/runtime building blocks. PlantUML source: [`container.puml`](./container.puml)
- [Component view](./components.md): major components inside the Streamlit application container. PlantUML source: [`components.puml`](./components.puml)
- [Dynamic view](./dynamic-turn.md): one chat turn from submit to persisted reply. PlantUML source: [`dynamic-turn.puml`](./dynamic-turn.puml)

## Current modeling notes

- VentureScope is still modeled as one application system, not as multiple deployed services.
- The outer conversation graph remains linear:
  `route_if_needed -> planner_step -> persist`.
- The nested planner subgraph owns iterative field acquisition, interrupt/resume, web-search attempts, and calculator triggering.
- The router is an internal subsystem. It is not an external service.
- Router profile scoring comes from the agent's own `classify` tool call and is normalized by `router/classifier.py`; there is no separate logprobs classifier in the current architecture.
- `src/venturescope/contracts/` is now the canonical business-document layer. `src/venturescope/schema/` remains a compatibility/profile-definition layer.
- The Streamlit app now exposes two user surfaces in one process:
  - the chat workflow,
  - a calculator tab seeded from the latest persisted `BusinessDocument` snapshot.
- PostgreSQL has two ownership domains inside one database instance:
  - `public` for conversations, ordered messages, and schema snapshots,
  - `langgraph` for checkpointed workflow state.
- Planner search may use external providers depending on configuration (`gemini`, `brave`, `serper`, `firecrawl`, or fallback paths). In fake mode or when search backends are unavailable, the planner degrades to no-op search behavior.

## Rendering notes

- The C4 diagrams now live as C4-PlantUML source files in this directory.
- The Markdown pages are intentionally lightweight wrappers around the `.puml` sources so the narrative stays readable even where PlantUML is not rendered automatically.
- Render local SVG and PNG files with `make c4-render`.
- Generated artifacts are written to `docs/c4/rendered/` and are ignored by git.
- The render path uses the `plantuml/plantuml:latest` Docker image, so Docker access is required.
- The current `.puml` files include C4-PlantUML from GitHub raw URLs, so rendering also requires network access.

## Primary source files behind these diagrams

- `src/venturescope/app.py`
- `src/venturescope/config.py`
- `src/venturescope/conversation/graph.py`
- `src/venturescope/conversation/manager.py`
- `src/venturescope/conversation/state.py`
- `src/venturescope/conversation/router_adapter.py`
- `src/venturescope/conversation/checkpointer.py`
- `src/venturescope/planner/__init__.py`
- `src/venturescope/planner/agent.py`
- `src/venturescope/planner/schema.py`
- `src/venturescope/router/dialog.py`
- `src/venturescope/router/classifier.py`
- `src/venturescope/contracts/IMPLEMENTATION.md`
- `src/venturescope/db/models.py`
- `src/venturescope/ui/panel.py`
- `src/venturescope/calculators/__init__.py`
- `src/venturescope/observability/logging.py`

## Related documents

- `docs/conversation-manager-spec.md`
- `docs/adr/adr-0001-langgraph-checkpointer-canonical-conversation-state.md`
- `docs/adr/adr-0002-business-document-contracts.md`
