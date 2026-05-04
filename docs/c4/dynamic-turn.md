# VentureScope — C4 dynamic view for one chat turn

```mermaid
C4Dynamic
title VentureScope dynamic diagram for one user turn

Person(founder, "Founder / analyst", "Uses the chat UI in a browser.")
System_Ext(openai, "OpenAI API", "External LLM service used in real mode.")
ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Public schema plus langgraph schema.")

Container_Boundary(app_boundary, "Streamlit application") {
    Component(ui, "Streamlit UI", "app.py", "Queues input, renders disabled state, and rerenders history and suggestions.")
    Component(manager, "ConversationManager", "manager.py", "Coordinates idempotent turn handling.")
    Component(repos, "Public repositories", "repositories.py", "Persists conversations, messages, and schema snapshots.")
    Component(graph, "LangGraph workflow", "graph.py", "Runs route_if_needed -> extract_if_applicable -> decide_stop -> compose_reply -> advance.")
    Component(router_adapter, "Conversation router adapter", "router_adapter.py", "Bridges graph routing to the router dialog and confirmation step.")
    Component(router_engine, "Schema router module", "router/*", "Runs agentic routing, evidence checks, and classifier scoring.")
    Component(extractor, "BusinessSchemaExtractor", "extractor.py", "Merges validated structured output into the prior schema.")
    Component(llm, "LLM abstraction", "llm/*", "Handles completion, structured output, tool calls, and classifier requests.")
    Component(checkpointer, "Checkpointer adapter", "checkpointer.py", "Provides PostgresSaver-backed runtime state.")
}

Rel(founder, ui, "1. Submit a message or click a suggested answer")
Rel(ui, manager, "2. On the second rerun, call handle_user_message(conversation_id, text, client_message_id)")
Rel(manager, repos, "3. Append or deduplicate the user message; reject overlapping in-flight turns")
Rel(manager, repos, "4. Load ordered message history for prompt context")
Rel(manager, graph, "5. Invoke run_turn with thread_id = str(conversation_id)")
Rel(graph, checkpointer, "6. Read the prior ConversationState from langgraph tables")
Rel(graph, router_adapter, "7. If no profile is locked yet, advance routing / confirmation")
Rel(router_adapter, router_engine, "8. Start or continue the router dialog in agentic mode")
Rel(router_engine, llm, "9. Use agent turns, evidence extraction, and classifier scoring as needed")
Rel(graph, extractor, "10. If a schema question was already asked, extract the latest answer")
Rel(extractor, llm, "11. Request structured extraction and validate the merged schema")
Rel(graph, llm, "12. Compose the next question, retry prompt, or final summary")
Rel(llm, openai, "13. Call OpenAI in real mode", "HTTPS")
Rel(graph, checkpointer, "14. Persist updated profile, question index, suggested answers, and prior schema")
Rel(manager, repos, "15. Append assistant reply, create a snapshot if schema changed, and mark the user turn complete or failed")
Rel(repos, postgres, "16. Write public rows", "SQLAlchemy")
Rel(checkpointer, postgres, "17. Write langgraph checkpoint rows", "psycopg / PostgresSaver")
Rel(ui, founder, "18. Rerender history, suggested answers, and the next prompt")

UpdateRelStyle(founder, ui, $offsetY="-30")
UpdateRelStyle(ui, manager, $offsetY="-10")
UpdateRelStyle(manager, graph, $offsetX="70", $offsetY="-20")
UpdateRelStyle(graph, extractor, $offsetX="40", $offsetY="15")
UpdateRelStyle(graph, llm, $offsetX="50", $offsetY="-20")
UpdateRelStyle(manager, repos, $offsetX="-90", $offsetY="20")
UpdateRelStyle(repos, postgres, $offsetY="25")
UpdateRelStyle(checkpointer, postgres, $offsetX="30", $offsetY="-20")
```

## Behavior emphasized here

- The UI uses a two-phase rerun so the disabled chat input state is visible while
  a turn is in progress.
- The manager persists the user message before workflow execution, short-circuits
  duplicate `client_message_id` submissions when possible, and persists the
  assistant reply after workflow execution.
- The first routing turns may produce a router clarification question, a profile
  confirmation question, or an unresolved final reply before schema extraction
  starts.
- The graph owns question progression, retry behavior, suggested answers, and
  prior schema through checkpointed state rather than SQL reconstruction.
- Public product data and graph runtime state share PostgreSQL, but not the same
  ownership boundary.
