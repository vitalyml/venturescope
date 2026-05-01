# VentureScope — C4 container view (schema branch)

```mermaid
C4Container
title VentureScope container diagram for latest origin/schema

Person(founder, "Founder / analyst", "Chats with VentureScope, confirms routing, and answers follow-up questions.")
System_Ext(openai, "OpenAI API", "External model provider for tool turns, structured extraction, and assistant text generation.")

System_Boundary(venturescope_boundary, "VentureScope") {
    Container(app, "Streamlit application", "Python 3.12, Streamlit, LangGraph, SQLAlchemy, Pydantic", "Runs the chat UI, ConversationManager, graph nodes, router adapter, router package, extraction pipeline, and reply composition.")
    ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Stores conversations, messages, and schema snapshots in public tables, plus LangGraph runtime state in the langgraph schema.")
}

Rel(founder, app, "Uses", "Browser")
Rel(app, openai, "Uses for router turns, extraction, and assistant replies", "HTTPS")
Rel(app, postgres, "Reads and writes public data and checkpointer state", "SQLAlchemy / psycopg / PostgresSaver")

UpdateRelStyle(founder, app, $offsetY="-20")
UpdateRelStyle(app, openai, $offsetY="-30")
UpdateRelStyle(app, postgres, $offsetY="18")
```

## Container responsibilities

### Streamlit application

- `src/venturescope/app.py` is the primary UI runtime, including prompt queuing, history rendering, suggested-answer buttons, and cached construction of the manager, graph, router, extractor, and checkpointer.
- `src/venturescope/conversation/manager.py` persists user turns, invokes `run_turn()`, and finalizes assistant replies plus optional schema snapshots.
- `src/venturescope/conversation/graph.py` owns the turn workflow nodes: `route_if_needed`, `extract_if_applicable`, `decide_stop`, `compose_reply`, and `advance`.
- `src/venturescope/conversation/router_adapter.py` translates the router package into the conversation graph contract and adds confirmation handling before a profile becomes `detected_profile`.
- `src/venturescope/router/` supplies the newer routing protocol: evidence gating, open-ended and option-based questions, unresolved resolutions, and distribution-based finalization.
- `src/venturescope/extraction/extractor.py` merges structured LLM output into a validated `BusinessSchema`.

### PostgreSQL database

- `src/venturescope/db/models.py` and `src/venturescope/db/repositories.py` manage durable product data in `public`.
- `src/venturescope/conversation/checkpointer.py` configures a separate LangGraph persistence domain in `settings.langgraph_schema`.

## State and support workflows

- Product conversation state is split by ownership: `ConversationState` and router session payloads live in the checkpointer, while conversations/messages/snapshots live in SQL.
- Schema profile assets live in `src/venturescope/schema/profiles/*.json`; router shaping metadata is loaded via `RouterProfile` and `RouterProfileRouting` in `src/venturescope/router/profiles.py`.
- `src/venturescope/router/app.py` and `src/venturescope/router/evaluator.py` are real branch entrypoints, but they are support workflows rather than the main product container.
