# VentureScope — C4 container view

```mermaid
C4Container
title VentureScope container diagram

Person(founder, "Founder / analyst", "Uses the chat UI to describe a business idea and answer follow-up questions.")
System_Ext(openai, "OpenAI API", "External LLM service used outside fake mode.")

System_Boundary(venturescope_boundary, "VentureScope") {
    Container(streamlit_app, "Streamlit application", "Python 3.12, Streamlit", "Renders the chat UI, orchestrates turns, runs the LangGraph workflow, and coordinates persistence.")
    ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Stores public application tables and langgraph checkpoint tables in separate schemas.")
}

Rel(founder, streamlit_app, "Uses", "Browser")
Rel(streamlit_app, openai, "Uses for completions and structured extraction", "HTTPS")
Rel(streamlit_app, postgres, "Reads and writes conversations, messages, snapshots, and checkpoints", "SQLAlchemy + psycopg")

UpdateRelStyle(founder, streamlit_app, $offsetY="-20")
UpdateRelStyle(streamlit_app, openai, $offsetY="-30")
UpdateRelStyle(streamlit_app, postgres, $offsetY="20")
```

## Container responsibilities

### Streamlit application

- `src/venturescope/app.py` handles the web UI, rerun-safe state, and cached resource construction.
- `src/venturescope/conversation/manager.py` owns the transactional turn lifecycle.
- `src/venturescope/conversation/graph.py` runs the LangGraph state machine.
- `src/venturescope/extraction/`, `src/venturescope/router/`, and `src/venturescope/llm/` provide extraction, routing, and model abstractions.

### PostgreSQL database

- `public` schema stores `conversations`, `messages`, and `schema_snapshots` from `src/venturescope/db/models.py`.
- `langgraph` schema stores checkpoint state configured by `src/venturescope/conversation/checkpointer.py`.
