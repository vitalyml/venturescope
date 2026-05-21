# VentureScope C4 diagrams

This C4 set describes the current VentureScope codebase on this branch.

It reflects a single Streamlit application that combines:

- chat UI and conversation history,
- sidebar search settings,
- `ConversationManager` turn orchestration,
- the outer LangGraph conversation workflow,
- the nested planner subgraph,
- the top-level search subagent,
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
- The planner now calls a top-level `src/venturescope/search/` subagent for web-backed evidence collection rather than owning search implementation inside `planner/`.
- The router is an internal subsystem. It is not an external service.
- Router profile scoring comes from the agent's own `classify` tool call and is normalized by `router/classifier.py`; there is no separate logprobs classifier in the current architecture.
- `src/venturescope/contracts/` is now the canonical business-document layer. `src/venturescope/schema/` remains a compatibility/profile-definition layer.
- The Streamlit app now exposes two user surfaces in one process:
  - the chat workflow,
  - a calculator tab seeded from the latest persisted `BusinessDocument` snapshot.
- The sidebar also exposes a session-scoped Settings panel for search runtime overrides (`max_tool_calls`, `max_parallel_searches`, `top_k`, `adk_model`).
- PostgreSQL has two ownership domains inside one database instance:
  - `public` for conversations, ordered messages, schema snapshots, and `search_cache`,
  - `langgraph` for checkpointed workflow state.
- The current calculator surface is end-to-end for the `subscription_recurring` profile; other profiles may route and collect data but do not yet have calculator parity.
- The current search flow uses OpenAI-compatible model calls plus Gemini grounding and page fetch/extraction; in fake mode the LLM layer can be swapped for deterministic doubles.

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
- `src/venturescope/search/__init__.py`
- `src/venturescope/search/public.py`
- `src/venturescope/search/agent.py`
- `src/venturescope/search/subsearch.py`
- `src/venturescope/search/cache.py`
- `src/venturescope/search/config.py`
- `src/venturescope/search/engine.py`
- `src/venturescope/router/dialog.py`
- `src/venturescope/router/classifier.py`
- `src/venturescope/router/profiles.py`
- `src/venturescope/contracts/IMPLEMENTATION.md`
- `src/venturescope/db/models.py`
- `src/venturescope/ui/settings_panel.py`
- `src/venturescope/ui/calculator.py`
- `src/venturescope/ui/charts.py`
- `src/venturescope/ui/panel.py`
- `src/venturescope/calculators/__init__.py`
- `src/venturescope/observability/logging.py`

## Related documents

- `docs/conversation-manager-spec.md`
- `docs/adr/adr-0001-langgraph-checkpointer-canonical-conversation-state.md`
- `docs/adr/adr-0002-business-document-contracts.md`
