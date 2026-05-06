# VentureScope — C4 container view

```mermaid
C4Container
title VentureScope container diagram

Person(founder, "Founder / analyst", "Uses the chat UI to describe a business idea and answer follow-up questions.")
System_Ext(openai, "OpenAI API", "External LLM provider used outside fake mode.")
ContainerDb_Ext(postgres, "PostgreSQL database", "PostgreSQL 16", "Stores public application tables and langgraph checkpoint tables in separate schemas of the same database.")

System_Boundary(venturescope_boundary, "VentureScope") {
    Container(streamlit_app, "Streamlit application", "Python 3.12, Streamlit, LangGraph", "Runs the chat UI, ConversationManager, outer conversation graph, nested planner graph wrapper, router adapter/router module, and persistence integrations in one process.")
}

Rel(founder, streamlit_app, "Uses", "Browser")
Rel(streamlit_app, openai, "Uses for router and planner model work in real mode", "HTTPS")
Rel(streamlit_app, postgres, "Reads and writes public rows and langgraph checkpoints", "SQLAlchemy + psycopg / PostgresSaver")

UpdateRelStyle(founder, streamlit_app, $offsetY="-20")
UpdateRelStyle(streamlit_app, openai, $offsetY="-30")
UpdateRelStyle(streamlit_app, postgres, $offsetY="20")
```

## Container responsibilities

### Streamlit application

- `src/venturescope/app.py` handles the web UI, URL/query-param conversation
  restore, suggested-answer buttons, and the two-phase rerun submit flow that
  visibly disables input while a turn is running.
- `src/venturescope/conversation/manager.py` owns the transactional turn
  lifecycle, duplicate-submit handling, read-side history APIs, and assistant
  reply / snapshot persistence.
- `src/venturescope/conversation/graph.py` plus
  `src/venturescope/conversation/state.py` run the checkpoint-backed outer
  conversation workflow:
  `route_if_needed -> planner_step -> persist`.
- `src/venturescope/planner/` contains a nested planner graph used from the
  outer graph after a profile is detected. It owns iterative field selection,
  planner-local state, interrupt/resume for user questions, and schema updates.
- `src/venturescope/conversation/router_adapter.py` bridges the outer graph to
  the standalone router dialog and adds profile confirmation plus fixed-profile
  routing.
- `src/venturescope/router/` contains the standalone agentic router dialog,
  including agent turns, classifier scoring, monetization evidence checks, and
  unresolved outcomes.
- `src/venturescope/schema/` provides the canonical `BusinessSchema` and profile
  definitions used by both router and planner.

### PostgreSQL database

- `public` stores `conversations`, `messages`, and `schema_snapshots` from
  `src/venturescope/db/models.py`.
- `langgraph` stores checkpoint tables created through
  `PostgresSaver.setup()` and accessed via
  `src/venturescope/conversation/checkpointer.py`.
- The same checkpointer infrastructure persists two logical workflow threads per
  conversation:
  - outer conversation thread: `str(conversation_id)`
  - planner subgraph thread: `f"{conversation_id}:planner"`
- The checkpointer sets `search_path` to `<langgraph>, public` so workflow
  state is logically separated from Alembic-managed product tables inside the
  same database.

## Why there are only two containers

- The current branch does **not** deploy the planner, router, or checkpointer as
  independent services.
- The router module and planner subgraph are runtime components inside the same
  Python process as the Streamlit application.
- OpenAI and PostgreSQL are the only external runtime systems this branch
  depends on.
