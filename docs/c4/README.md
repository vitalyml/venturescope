# VentureScope C4 diagrams

This C4 set describes the architecture implemented on the current branch.
It reflects the current Streamlit application, the `ConversationManager`, the
outer LangGraph conversation workflow, the nested planner subgraph, the
conversation-side router adapter plus standalone router module, and the split
between SQL product data in `public` and checkpointed runtime state in
`langgraph`.

## Diagram set

- [System context](./system-context.md): users, external systems, and the
  VentureScope system boundary.
- [Container view](./container.md): the runtime/deployable building blocks of
  the current app.
- [Component view](./components.md): the main components inside the Streamlit
  application container.
- [Dynamic view](./dynamic-turn.md): the runtime flow for one user turn,
  including router interaction and the nested planner step.

## Current modeling notes

- The root `docs/c4/` directory is the active architecture description for the
  current branch.
- VentureScope is modeled as one application system, not as separate services.
  The Streamlit process contains the UI, manager, outer conversation graph,
  planner wrapper, router adapter, router module, schema logic, and LLM client
  abstractions.
- The current conversation flow has two LangGraph layers:
  - an **outer conversation graph** with the shape
    `route_if_needed -> planner_step -> persist`
  - a **nested planner graph** with the shape
    `plan -> search|reflect|ask_user|finish`, where `search` is currently a
    stub and `ask_user` uses `interrupt` / `Command(resume=...)` internally
- PostgreSQL is one external runtime dependency with two persistence ownership domains used by VentureScope:
  - `public` for product-facing conversations, ordered messages, and schema
    snapshots
  - `langgraph` for checkpointed runtime state owned by LangGraph
- The current branch uses the conversation-side router adapter in
  `src/venturescope/conversation/router_adapter.py`. It can drive:
  - the standalone agentic router dialog (`VENTURESCOPE_ROUTER=agentic`)
  - a deterministic fixed-profile router (`VENTURESCOPE_ROUTER=fixed:<profile>`)
- The planner owns iterative field collection after routing. The older
  extractor-driven outer-graph loop is no longer the primary runtime model.
- There are two checkpointed threads per active conversation:
  - `thread_id = str(conversation_id)` for the outer conversation graph
  - `thread_id = f"{conversation_id}:planner"` for the planner subgraph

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
- `src/venturescope/planner/schema_adapter.py`
- `src/venturescope/planner/config.py`
- `src/venturescope/router/dialog.py`
- `src/venturescope/router/agent.py`
- `src/venturescope/router/classifier.py`
- `src/venturescope/db/models.py`
- `src/venturescope/db/repositories.py`

## Related documents

- `docs/current-planner-behavior.md`
- `docs/adr/0002-planner-subgraph.md`
- `docs/adr/adr-0001-langgraph-checkpointer-canonical-conversation-state.md`
