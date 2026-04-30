# VentureScope — C4 dynamic view for one planner-driven turn

```mermaid
C4Dynamic
title VentureScope dynamic diagram for one planner-driven user turn

Person(founder, "Founder / analyst", "Uses the chat UI in a browser.")
System_Ext(openai, "OpenAI API", "External LLM service used in real mode.")
System_Ext(tavily, "Tavily API", "Optional planner search service.")
ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Public schema plus langgraph schema.")

Container_Boundary(app_boundary, "Streamlit application") {
    Component(ui, "Streamlit UI", "app.py", "Collects chat input and renders history.")
    Component(manager, "ConversationManager", "manager.py", "Coordinates start/resume turn handling.")
    Component(repos, "Repositories", "repositories.py", "Persists conversations, messages, and schema snapshots.")
    Component(hybrid_extractor, "BusinessSchemaExtractor", "extractor.py", "Extracts non-planner fields into BusinessSchema.")
    Component(idea_extractor, "BusinessIdeaExtractor", "idea_extractor.py", "Builds BusinessIdea on first planner turn.")
    Component(adapter, "PlannerAdapter", "adapter.py", "Bridges manager and planner interrupts.")
    Component(planner_graph, "Planner graph", "agent.py", "Runs ReAct planning and ask_user interrupts.")
    Component(projection, "SchemaProjection", "schema_projection.py", "Projects BusinessPlan into BusinessSchema partials.")
    Component(checkpointer, "Shared checkpointer", "checkpointer.py", "Provides planner and conversation checkpoint access.")
    Component(llm, "LLM client", "llm/*", "Handles completion and structured-output calls.")
}

Rel(founder, ui, "1. Submit a message")
Rel(ui, manager, "2. handle_user_message(conversation_id, text, client_message_id)")
Rel(manager, repos, "3. Append or deduplicate the user message; mark turn processing")
Rel(manager, adapter, "4. Probe whether planner is awaiting user")
Rel(manager, hybrid_extractor, "5. Extract non-planner fields from user text")
Rel(manager, idea_extractor, "6. Build BusinessIdea when starting planner")
Rel(idea_extractor, llm, "7. Request structured extraction")
Rel(manager, adapter, "8. Start or resume planner work")
Rel(adapter, planner_graph, "9. Invoke planner graph with interrupt/resume semantics")
Rel(planner_graph, checkpointer, "10. Read and write planner checkpoint state")
Rel(planner_graph, llm, "11. Reason about next action and assistant reply")
Rel(planner_graph, tavily, "12. Search the web when enabled", "HTTPS")
Rel(adapter, projection, "13. Project BusinessPlan snapshot into BusinessSchema")
Rel(manager, repos, "14. Persist assistant reply, snapshot changes, and final turn status")
Rel(repos, postgres, "15. Write public rows", "SQLAlchemy")
Rel(checkpointer, postgres, "16. Write langgraph checkpoint rows", "psycopg / PostgresSaver")
Rel(llm, openai, "17. Call OpenAI in real mode", "HTTPS")
Rel(ui, founder, "18. Rerender updated history, validation message, or next planner question")

UpdateRelStyle(founder, ui, $offsetY="-30")
UpdateRelStyle(ui, manager, $offsetY="-10")
UpdateRelStyle(manager, adapter, $offsetX="70", $offsetY="-25")
UpdateRelStyle(manager, hybrid_extractor, $offsetX="-40", $offsetY="10")
UpdateRelStyle(manager, idea_extractor, $offsetX="10", $offsetY="30")
UpdateRelStyle(adapter, planner_graph, $offsetX="60", $offsetY="-15")
UpdateRelStyle(adapter, projection, $offsetX="55", $offsetY="25")
UpdateRelStyle(planner_graph, tavily, $offsetX="35", $offsetY="-10")
UpdateRelStyle(repos, postgres, $offsetY="25")
UpdateRelStyle(checkpointer, postgres, $offsetX="30", $offsetY="-20")
```

## Behavior emphasized here

- A start turn and a resume turn share the same manager entrypoint, but the adapter decides whether the planner is resuming from an interrupt.
- The manager still owns product persistence, while the planner graph owns interruptible runtime state through checkpointing.
- Hybrid extraction and schema projection sit on opposite sides of the planner loop: one captures non-planner fields from user text, the other turns planner output into the durable snapshot model.
- Tavily is optional and should collapse to a no-search path when planner search is disabled.
