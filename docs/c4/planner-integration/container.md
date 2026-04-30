# VentureScope — C4 container view (planner integration)

```mermaid
C4Container
title VentureScope container diagram with planner integration

Person(founder, "Founder / analyst", "Uses the chat UI to start a business interview and answer planner questions.")
System_Ext(openai, "OpenAI API", "External LLM service used for extraction and planner reasoning.")
System_Ext(tavily, "Tavily API", "Optional web search service used by the planner.")

System_Boundary(venturescope_boundary, "VentureScope") {
    Container(streamlit_app, "Streamlit application", "Python 3.12, Streamlit", "Renders the chat UI, orchestrates planner-driven turns, runs hybrid extraction, and coordinates persistence.")
    ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Stores public application tables and langgraph checkpoint tables for both conversation and planner flows.")
}

Rel(founder, streamlit_app, "Uses", "Browser")
Rel(streamlit_app, openai, "Uses for BusinessIdea extraction, hybrid extraction, and planner reasoning", "HTTPS")
Rel(streamlit_app, tavily, "Uses for planner web search when enabled", "HTTPS")
Rel(streamlit_app, postgres, "Reads and writes conversations, messages, snapshots, and checkpoint state", "SQLAlchemy + psycopg")

UpdateRelStyle(founder, streamlit_app, $offsetY="-20")
UpdateRelStyle(streamlit_app, openai, $offsetY="-30")
UpdateRelStyle(streamlit_app, tavily, $offsetY="-5")
UpdateRelStyle(streamlit_app, postgres, $offsetY="20")
```

## Container responsibilities

### Streamlit application

- `src/venturescope/app.py` still handles the UI and cached resource construction.
- `src/venturescope/conversation/manager.py` becomes the interrupt/resume orchestration layer.
- `src/venturescope/planner/` owns planner graph execution, planner-state inspection, pre-flight idea extraction, and schema projection.
- `src/venturescope/extraction/` remains in place for hybrid extraction of non-planner fields into `BusinessSchema`.

### PostgreSQL database

- `public` schema still stores `conversations`, `messages`, and `schema_snapshots` from `src/venturescope/db/models.py`.
- `langgraph` schema now stores checkpoints for both the conversation flow and the planner flow, sharing one PostgresSaver pool with distinct thread/namespace conventions.
