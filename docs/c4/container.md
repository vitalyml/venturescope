# VentureScope — C4 container view

```mermaid
C4Container
title VentureScope container diagram

Person(founder, "Founder / analyst", "Uses the chat UI to describe a business idea and answer follow-up questions.")
System_Ext(openai, "OpenAI API", "External LLM service used outside fake mode.")

System_Boundary(venturescope_boundary, "VentureScope") {
    Container(streamlit_app, "Streamlit application", "Python 3.12, Streamlit, LangGraph", "Runs the chat UI, ConversationManager, router adapter/router module, extraction logic, and checkpoint-backed workflow in one process.")
    ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Stores public application tables and langgraph checkpoint tables in separate schemas.")
}

Rel(founder, streamlit_app, "Uses", "Browser")
Rel(streamlit_app, openai, "Uses for router agent/classifier work, extraction, and reply generation in real mode", "HTTPS")
Rel(streamlit_app, postgres, "Reads and writes public rows and langgraph checkpoints", "SQLAlchemy + psycopg / PostgresSaver")

UpdateRelStyle(founder, streamlit_app, $offsetY="-20")
UpdateRelStyle(streamlit_app, openai, $offsetY="-30")
UpdateRelStyle(streamlit_app, postgres, $offsetY="20")
```

## Container responsibilities

### Streamlit application

- `src/venturescope/app.py` handles the web UI, query-param conversation
  restore, suggested-answer buttons, and the two-phase rerun submit flow that
  visibly disables input while a turn is running.
- `src/venturescope/conversation/manager.py` owns the transactional turn
  lifecycle, duplicate-submit handling, and read-side history APIs.
- `src/venturescope/conversation/graph.py` plus
  `src/venturescope/conversation/state.py` run the checkpoint-backed
  `route_if_needed -> extract_if_applicable -> decide_stop -> compose_reply -> advance`
  workflow.
- `src/venturescope/conversation/router_adapter.py` bridges the graph to the
  router dialog, adds profile confirmation, and supports `fixed:<profile>` mode.
- `src/venturescope/router/`, `src/venturescope/extraction/`,
  `src/venturescope/llm/`, and `src/venturescope/schema/` provide routing,
  extraction, model access, and canonical schema/profile definitions.

### PostgreSQL database

- `public` stores `conversations`, `messages`, and `schema_snapshots` from
  `src/venturescope/db/models.py`.
- `langgraph` stores checkpoint tables created through
  `PostgresSaver.setup()` and accessed via
  `src/venturescope/conversation/checkpointer.py`.
- The checkpointer sets `search_path` to `<langgraph>, public` so workflow
  state stays isolated from Alembic-managed product tables.
