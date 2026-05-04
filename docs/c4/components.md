# VentureScope — C4 component view

```mermaid
C4Component
title VentureScope component diagram (Streamlit application container)

Person(founder, "Founder / analyst", "Uses the chat UI in a browser.")
System_Ext(openai, "OpenAI API", "LLM provider for the real client.")
ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Public tables plus langgraph checkpoint tables.")

Container_Boundary(app_boundary, "Streamlit application") {
    Component(ui, "Streamlit UI", "src/venturescope/app.py", "Renders history, sidebar conversation list, suggested answers, and the two-phase rerun submit flow.")
    Component(manager, "ConversationManager", "src/venturescope/conversation/manager.py", "Idempotent turn façade that persists user messages, runs the graph, persists replies/snapshots, and exposes history.")
    Component(repos, "Public repositories", "src/venturescope/db/repositories.py", "Session-scoped persistence helpers for conversations, ordered messages, and schema snapshots in the public schema.")
    Component(graph, "LangGraph conversation workflow", "src/venturescope/conversation/graph.py", "Runs route_if_needed -> extract_if_applicable -> decide_stop -> compose_reply -> advance using checkpointed ConversationState.")
    Component(checkpointer, "Checkpointer adapter", "src/venturescope/conversation/checkpointer.py", "Builds the PostgresSaver-backed langgraph persistence with schema-isolated connections.")
    Component(router_adapter, "Conversation router adapter", "src/venturescope/conversation/router_adapter.py", "Bridges the graph to the router dialog, adds profile confirmation, and supports fixed-profile routing.")
    Component(router_engine, "Schema router module", "src/venturescope/router/*", "Runs the agentic routing dialog, revenue-evidence gate, and classifier-based profile selection.")
    Component(extractor, "BusinessSchemaExtractor", "src/venturescope/extraction/extractor.py", "Builds extraction prompts, deep-merges partial schema output, and validates against BusinessSchema.")
    Component(llm, "LLM abstraction", "src/venturescope/llm/*", "Swaps between FakeLLMClient and OpenAIClient for completion, structured output, tools, and classifier calls.")
    Component(schema_profiles, "Business schema + profile definitions", "src/venturescope/schema/*", "Defines BusinessSchema and profile JSON used for question order, terminology, and completeness checks.")
}

Rel(founder, ui, "Uses", "Browser")
Rel(ui, manager, "Starts conversations, loads history, reads suggested answers, and submits user turns")
Rel(manager, repos, "Reads and writes product data")
Rel(manager, graph, "Invokes run_turn(thread_id=conversation_id) and reads checkpointed suggested answers")
Rel(graph, checkpointer, "Reads and writes ConversationState via the compiled graph")
Rel(graph, router_adapter, "Advances routing and profile confirmation before schema questioning")
Rel(router_adapter, router_engine, "Starts or continues the router dialog in agentic mode")
Rel(router_engine, llm, "Uses agent turns, evidence extraction, and classifier scoring")
Rel(router_engine, schema_profiles, "Loads concrete profile definitions and terminology")
Rel(graph, extractor, "Extracts structured fields from the latest answered schema question")
Rel(graph, llm, "Uses to compose assistant questions and the final summary")
Rel(graph, schema_profiles, "Loads profile questions and validates completion")
Rel(extractor, llm, "Uses structured-output calls")
Rel(extractor, schema_profiles, "Validates merged schema against BusinessSchema")
Rel(repos, postgres, "Reads and writes public schema tables", "SQLAlchemy")
Rel(checkpointer, postgres, "Reads and writes langgraph checkpoint tables", "psycopg / PostgresSaver")
Rel(llm, openai, "Calls external model APIs in real mode", "HTTPS")

UpdateRelStyle(ui, manager, $offsetY="-20")
UpdateRelStyle(manager, repos, $offsetX="-70", $offsetY="20")
UpdateRelStyle(manager, graph, $offsetX="50", $offsetY="-10")
UpdateRelStyle(graph, extractor, $offsetX="40", $offsetY="20")
UpdateRelStyle(graph, llm, $offsetX="50", $offsetY="-25")
UpdateRelStyle(repos, postgres, $offsetY="25")
UpdateRelStyle(checkpointer, postgres, $offsetX="40", $offsetY="-20")
```

## Why this component split

- `ConversationManager` is the transactional seam between UI concerns and workflow concerns.
- The LangGraph workflow owns runtime progression state; the repositories do not.
- `conversation/router_adapter.py` is modeled separately because the current
  branch adds conversation-specific behavior on top of the generic router module:
  profile confirmation, fixed-profile mode, and translation between router and
  graph state.
- `BusinessSchemaExtractor` is separated because extraction, merge, and
  validation are a distinct responsibility from reply composition.
- Routing, schema/profile definitions, and the LLM abstraction are stable
  supporting components used by the workflow rather than by the UI directly.
