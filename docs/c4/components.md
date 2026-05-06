# VentureScope — C4 component view

```mermaid
C4Component
title VentureScope component diagram (Streamlit application container)

Person(founder, "Founder / analyst", "Uses the chat UI in a browser.")
System_Ext(openai, "OpenAI API", "LLM provider for the real planner and router paths.")
ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Public tables plus langgraph checkpoint tables.")

Container_Boundary(app_boundary, "Streamlit application") {
    Component(ui, "Streamlit UI", "src/venturescope/app.py", "Renders history, sidebar conversation list, suggested answers, and the two-phase rerun submit flow.")
    Component(manager, "ConversationManager", "src/venturescope/conversation/manager.py", "Idempotent turn façade that persists user messages, runs the outer graph, persists replies/snapshots, and exposes history.")
    Component(repos, "Public repositories", "src/venturescope/db/repositories.py", "Session-scoped persistence helpers for conversations, ordered messages, and schema snapshots in the public schema.")
    Component(outer_graph, "Outer conversation graph", "src/venturescope/conversation/graph.py", "Runs route_if_needed -> planner_step -> persist using checkpointed ConversationState.")
    Component(checkpointer, "Checkpointer adapter", "src/venturescope/conversation/checkpointer.py", "Builds PostgresSaver-backed langgraph persistence with schema-targeted connections and serializer registration.")
    Component(router_adapter, "Conversation router adapter", "src/venturescope/conversation/router_adapter.py", "Bridges the outer graph to the router dialog, adds profile confirmation, and supports fixed-profile routing.")
    Component(router_dialog, "Router dialog controller", "src/venturescope/router/dialog.py", "Owns RouterSession progression, tool-call execution, question flow, unresolved outcomes, and final routing results.")
    Component(router_agent, "Router agent turn runner", "src/venturescope/router/agent.py", "Calls the router LLM with tools and returns one normalized tool-using turn.")
    Component(router_classifier, "Router classifier + evidence gate", "src/venturescope/router/classifier.py + router/evidence.py", "Scores candidate profiles with logprobs and blocks premature profile selection when monetization evidence is missing.")
    Component(planner_wrapper, "Planner wrapper", "src/venturescope/planner/__init__.py", "Maps outer-turn calls to planner bootstrap or planner resume and converts planner interrupts into outer-step results.")
    Component(planner_graph, "Planner subgraph", "src/venturescope/planner/agent.py", "Runs the nested plan/search/observe/ask_user/reflect/finish workflow for iterative field collection.")
    Component(planner_schema, "Planner schema adapter", "src/venturescope/planner/schema.py + planner/schema_adapter.py", "Defines planner-local state and merges validated evidence into BusinessSchema leaves.")
    Component(planner_prompts, "Planner prompts + planner LLM selection", "src/venturescope/planner/prompts.py + planner/config.py", "Builds planner/observer/reflector prompts and selects planner-local model settings.")
    Component(schema_profiles, "Business schema + profile definitions", "src/venturescope/schema/*", "Defines BusinessSchema and profile JSON used for routing, field terminology, and final summaries.")
}

Rel(founder, ui, "Uses", "Browser")
Rel(ui, manager, "Starts conversations, loads history, reads suggested answers, and submits user turns")
Rel(manager, repos, "Reads and writes product data")
Rel(manager, outer_graph, "Invokes run_turn(thread_id=conversation_id) and reads checkpointed suggested answers")
Rel(outer_graph, checkpointer, "Reads and writes ConversationState via the compiled graph")
Rel(outer_graph, router_adapter, "Advances routing before planner-driven field collection starts")
Rel(router_adapter, router_dialog, "Starts or continues the router dialog in agentic mode")
Rel(router_dialog, router_agent, "Requests one agent tool-calling turn")
Rel(router_dialog, router_classifier, "Uses classifier scoring and monetization evidence gating")
Rel(router_agent, openai, "Calls model APIs in real mode", "HTTPS")
Rel(router_classifier, openai, "Calls model APIs in real mode", "HTTPS")
Rel(router_dialog, schema_profiles, "Loads concrete profile definitions and terminology")
Rel(outer_graph, planner_wrapper, "Bootstraps or resumes one planner step after profile detection")
Rel(planner_wrapper, planner_graph, "Invokes planner thread with initial state or Command(resume=user_message)")
Rel(planner_graph, planner_schema, "Reads planner state and merges evidence into BusinessSchema leaves")
Rel(planner_graph, planner_prompts, "Builds planner, observer, and reflector prompts with planner-local settings")
Rel(planner_graph, schema_profiles, "Uses selected profile metadata and empty-schema bootstrap")
Rel(planner_graph, openai, "Calls planner model APIs in real mode", "HTTPS")
Rel(repos, postgres, "Reads and writes public schema tables", "SQLAlchemy")
Rel(checkpointer, postgres, "Reads and writes langgraph checkpoint tables for outer and planner threads", "psycopg / PostgresSaver")

UpdateRelStyle(ui, manager, $offsetY="-20")
UpdateRelStyle(manager, repos, $offsetX="-75", $offsetY="20")
UpdateRelStyle(manager, outer_graph, $offsetX="65", $offsetY="-10")
UpdateRelStyle(outer_graph, planner_wrapper, $offsetX="55", $offsetY="18")
UpdateRelStyle(outer_graph, router_adapter, $offsetX="35", $offsetY="-20")
UpdateRelStyle(repos, postgres, $offsetY="25")
UpdateRelStyle(checkpointer, postgres, $offsetX="35", $offsetY="-20")
```

## Why this component split

- `ConversationManager` is the transactional seam between UI concerns and
  workflow concerns.
- The outer conversation graph owns user-visible orchestration state, but it no
  longer owns the full extraction loop itself.
- The planner is modeled explicitly because it is now a nested LangGraph
  workflow with its own thread, its own settings, and its own interrupt/resume
  semantics.
- The router adapter is modeled separately because it adds conversation-specific
  behavior on top of the standalone router module: profile confirmation,
  fixed-profile mode, and translation between router and conversation state.
- The router dialog, router agent, and router classifier/evidence logic are
  shown separately because the current branch no longer behaves like a single
  opaque router function.
- The planner schema adapter is separate from schema/profile definitions because
  it contains runtime heuristics such as field-source decisions and evidence
  merge rules rather than canonical schema ownership.

## Important current branch nuances

- `src/venturescope/extraction/` still exists, but it is no longer the primary
  orchestration component in the outer conversation flow. The planner owns the
  iterative field-collection loop.
- The planner graph contains a conceptual `search` branch, but the current
  runtime implementation leaves `search_node()` unwired and raises
  `NotImplementedError` if reached.
- The outer graph itself does **not** use LangGraph `interrupt` / `Command`.
  Those semantics are used inside the nested planner graph only.
