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
    Component(outer_graph, "Outer conversation graph", "conversation/graph.py", "Runs route_if_needed -> planner_step -> persist.")
    Component(router_adapter, "Conversation router adapter", "router_adapter.py", "Bridges routing to the standalone router dialog and confirmation step.")
    Component(router_dialog, "Router dialog", "router/dialog.py", "Runs RouterSession progression until a router question or routing result is produced.")
    Component(router_classifier, "Router classifier/evidence logic", "router/classifier.py + router/evidence.py", "Scores profiles and enforces monetization evidence rules.")
    Component(planner_wrapper, "Planner wrapper", "planner/__init__.py", "Bootstraps or resumes the nested planner thread once per outer turn.")
    Component(planner_graph, "Planner subgraph", "planner/agent.py", "Runs plan/search/observe/ask_user/reflect/finish and uses interrupt/resume internally.")
    Component(checkpointer, "Checkpointer adapter", "checkpointer.py", "Provides PostgresSaver-backed runtime state.")
}

Rel(founder, ui, "1. Submit a message or click a suggested answer")
Rel(ui, manager, "2. On the second rerun, call handle_user_message(conversation_id, text, client_message_id)")
Rel(manager, repos, "3. Append or deduplicate the user message; reject overlapping in-flight turns")
Rel(manager, repos, "4. Load ordered message history for prompt context")
Rel(manager, outer_graph, "5. Invoke run_turn with thread_id = str(conversation_id)")
Rel(outer_graph, checkpointer, "6. Read prior outer ConversationState from langgraph tables")
Rel(outer_graph, router_adapter, "7. If no profile is locked yet, advance routing / confirmation")
Rel(router_adapter, router_dialog, "8. Start or continue the router dialog")
Rel(router_dialog, router_classifier, "9. Score candidate profiles and enforce monetization evidence gating")
Rel(router_dialog, openai, "10. Call model APIs for agent turns and classifier work in real mode", "HTTPS")
Rel(outer_graph, planner_wrapper, "11. If profile is detected, bootstrap or resume one planner step")
Rel(planner_wrapper, planner_graph, "12. First planner turn: invoke initial state on thread_id = conversation_id:planner")
Rel(planner_wrapper, planner_graph, "13. Later planner turns: resume with Command(resume=user_message) on the same planner thread")
Rel(planner_graph, openai, "14. Call planner model APIs for planning, parsing, and reflection in real mode", "HTTPS")
Rel(planner_graph, checkpointer, "15. Persist planner-local state in the namespaced planner thread")
Rel(planner_wrapper, outer_graph, "16. Return question_text/suggested_answers/target_field or finalized/aborted status")
Rel(outer_graph, checkpointer, "17. Persist updated outer state including detected profile, assistant reply, suggested answers, and prior schema")
Rel(manager, repos, "18. Append assistant reply, create a snapshot if schema changed, and mark the user turn complete or failed")
Rel(repos, postgres, "19. Write public rows", "SQLAlchemy")
Rel(checkpointer, postgres, "20. Write outer and planner checkpoint rows", "psycopg / PostgresSaver")
Rel(ui, founder, "21. Rerender history, suggested answers, and the next prompt")

UpdateRelStyle(founder, ui, $offsetY="-30")
UpdateRelStyle(ui, manager, $offsetY="-10")
UpdateRelStyle(manager, outer_graph, $offsetX="70", $offsetY="-20")
UpdateRelStyle(outer_graph, planner_wrapper, $offsetX="35", $offsetY="18")
UpdateRelStyle(manager, repos, $offsetX="-90", $offsetY="20")
UpdateRelStyle(repos, postgres, $offsetY="25")
UpdateRelStyle(checkpointer, postgres, $offsetX="30", $offsetY="-20")
```

## Behavior emphasized here

- The UI uses a two-phase rerun so the disabled chat-input state is visible
  while a turn is in progress.
- The manager persists the user message before workflow execution, short-circuits
  duplicate `client_message_id` submissions when possible, and persists the
  assistant reply after workflow execution.
- The first routing turns may produce:
  - a router clarification question,
  - a profile confirmation question,
  - a finalized unresolved reply,
  - or a detected profile that unlocks planner work.
- Once a profile is detected, the outer graph does **one planner step per outer
  turn**. The planner itself may internally loop before it either:
  - interrupts with a user question,
  - finalizes with enough collected raw inputs,
  - or aborts after exhausting its iteration budget.
- The planner uses LangGraph `interrupt` / `Command(resume=...)` semantics on
  the planner thread only. The outer graph remains a one-shot invoke-per-turn
  workflow.
- Public product data and graph runtime state share PostgreSQL, but they do not
  share the same ownership boundary.
