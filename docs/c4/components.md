# VentureScope — C4 component view

```mermaid
C4Component
title VentureScope component diagram (Streamlit application container)

Person(founder, "Founder / analyst", "Uses the chat UI in a browser.")
System_Ext(openai, "OpenAI API", "LLM provider for the real client.")
ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Public tables plus langgraph checkpoint tables.")

Container_Boundary(app_boundary, "Streamlit application") {
    Component(ui, "Streamlit UI", "src/venturescope/app.py", "Renders chat history, sidebar conversation list, and submit flow.")
    Component(manager, "ConversationManager", "src/venturescope/conversation/manager.py", "Orchestrates one user turn end to end and preserves idempotency.")
    Component(repos, "Repositories", "src/venturescope/db/repositories.py", "Persist conversations, ordered messages, and schema snapshots in the public schema.")
    Component(graph, "LangGraph workflow", "src/venturescope/conversation/graph.py", "Classifies, extracts, decides completion, composes replies, and advances question state.")
    Component(checkpointer, "Checkpointer adapter", "src/venturescope/conversation/checkpointer.py", "Builds the PostgresSaver-backed checkpoint integration for LangGraph.")
    Component(extractor, "BusinessSchemaExtractor", "src/venturescope/extraction/extractor.py", "Builds extraction prompts, validates structured output, and deep-merges partial schema data.")
    Component(router, "Router", "src/venturescope/router/*", "Chooses the startup profile using stub or fixed routing strategies.")
    Component(llm, "LLM client", "src/venturescope/llm/*", "Provides fake or OpenAI-backed completion and structured-output calls.")
    Component(schema_profiles, "Business schema and profiles", "src/venturescope/schema/*", "Defines the canonical BusinessSchema and profile question definitions used by the workflow.")
}

Rel(founder, ui, "Uses", "Browser")
Rel(ui, manager, "Starts conversations, loads history, and submits user turns")
Rel(manager, repos, "Reads and writes product data")
Rel(manager, graph, "Invokes run_turn(thread_id=conversation_id)")
Rel(manager, schema_profiles, "Uses schema snapshots and conversation views")
Rel(graph, router, "Classifies the initial business idea")
Rel(graph, extractor, "Extracts structured fields from the latest user answer")
Rel(graph, llm, "Uses to compose assistant replies")
Rel(graph, schema_profiles, "Loads profile questions and validates completion")
Rel(graph, checkpointer, "Runs with PostgresSaver-backed state")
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
- `BusinessSchemaExtractor` is separated because extraction, merge, and validation are a distinct responsibility from reply composition.
- Routing, schema/profile definitions, and the LLM client are stable supporting components used by the workflow rather than by the UI directly.
