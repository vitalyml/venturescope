# VentureScope — C4 dynamic view for one chat turn

```mermaid
C4Dynamic
title VentureScope dynamic diagram for one user turn

Person(founder, "Founder / analyst", "Uses the chat UI in a browser.")
System_Ext(openai, "OpenAI API", "External LLM service used in real mode.")
ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Public schema plus langgraph schema.")

Container_Boundary(app_boundary, "Streamlit application") {
    Component(ui, "Streamlit UI", "app.py", "Collects chat input and renders history.")
    Component(manager, "ConversationManager", "manager.py", "Coordinates idempotent turn handling.")
    Component(repos, "Repositories", "repositories.py", "Persists conversations, messages, and schema snapshots.")
    Component(graph, "LangGraph workflow", "graph.py", "Runs classify → extract → decide_stop → compose_reply → advance.")
    Component(extractor, "BusinessSchemaExtractor", "extractor.py", "Merges validated structured output into the prior schema.")
    Component(router, "Router", "router/*", "Classifies the business idea into a profile.")
    Component(llm, "LLM client", "llm/*", "Handles completion and structured-output calls.")
    Component(checkpointer, "Checkpointer adapter", "checkpointer.py", "Provides PostgresSaver-backed runtime state.")
}

Rel(founder, ui, "1. Submit a message")
Rel(ui, manager, "2. handle_user_message(conversation_id, text, client_message_id)")
Rel(manager, repos, "3. Append or deduplicate the user message; mark turn processing")
Rel(manager, graph, "4. Invoke run_turn with thread_id = conversation_id")
Rel(graph, checkpointer, "5. Read prior checkpoint and persist updated runtime state")
Rel(graph, router, "6. Classify if no profile is selected yet")
Rel(graph, extractor, "7. Extract fields for the previous question when applicable")
Rel(extractor, llm, "8. Request structured output")
Rel(graph, llm, "9. Compose the assistant reply")
Rel(llm, openai, "10. Call OpenAI in real mode", "HTTPS")
Rel(manager, repos, "11. Persist assistant reply, snapshot changes, and final turn status")
Rel(repos, postgres, "12. Write public rows", "SQLAlchemy")
Rel(checkpointer, postgres, "13. Write langgraph checkpoint rows", "psycopg / PostgresSaver")
Rel(ui, founder, "14. Rerender updated history and next question")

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

- The manager persists the user message before workflow execution and persists the assistant reply after workflow execution.
- The graph owns question progression and retry behavior through checkpointed state rather than through SQL reconstruction.
- Public product data and graph runtime state share PostgreSQL, but not the same ownership boundary.
