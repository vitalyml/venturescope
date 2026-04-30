# VentureScope — C4 component view (planner integration)

```mermaid
C4Component
title VentureScope component diagram with planner integration

Person(founder, "Founder / analyst", "Uses the chat UI in a browser.")
System_Ext(openai, "OpenAI API", "LLM provider for extraction and planner reasoning.")
System_Ext(tavily, "Tavily API", "Optional planner search provider.")
ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "Public tables plus langgraph checkpoint tables.")

Container_Boundary(app_boundary, "Streamlit application") {
    Component(ui, "Streamlit UI", "src/venturescope/app.py", "Renders chat history, conversation selection, and input handling.")
    Component(manager, "ConversationManager", "src/venturescope/conversation/manager.py", "Coordinates idempotent start/resume turns, persistence, and planner integration.")
    Component(repos, "Repositories", "src/venturescope/db/repositories.py", "Persist conversations, ordered messages, and BusinessSchema snapshots in the public schema.")
    Component(router, "Router", "src/venturescope/router/*", "Classifies the initial business idea and persists profile metadata.")
    Component(hybrid_extractor, "BusinessSchemaExtractor", "src/venturescope/extraction/extractor.py", "Extracts non-planner fields such as churn, CAC, team size, and founding capital.")
    Component(idea_extractor, "BusinessIdeaExtractor", "src/venturescope/planner/idea_extractor.py", "Performs pre-flight structured extraction of BusinessIdea before planner startup.")
    Component(adapter, "PlannerAdapter", "src/venturescope/planner/adapter.py", "Bridges the manager to the planner graph, probes interrupts, enforces inner-loop caps, and surfaces validation issues.")
    Component(planner_graph, "Planner graph", "src/venturescope/planner/agent.py", "Runs the ReAct planner, uses ask_user interrupts, and fills a BusinessPlan working model.")
    Component(projection, "SchemaProjection", "src/venturescope/planner/schema_projection.py", "Projects BusinessPlan values into sparse BusinessSchema partials and merges them for snapshot persistence.")
    Component(checkpointer, "Shared checkpointer factory", "src/venturescope/conversation/checkpointer.py", "Builds PostgresSaver integrations for conversation and planner checkpoint namespaces.")
    Component(llm, "LLM client", "src/venturescope/llm/*", "Provides fake or OpenAI-backed completion and structured-output calls.")
    Component(schema_models, "Business schema and planner models", "src/venturescope/schema/* and src/venturescope/planner/schema.py", "Defines BusinessSchema, BusinessPlan, BusinessIdea, and validation rules.")
    Component(config, "Settings", "src/venturescope/config.py", "Provides planner caps, search gating, Tavily credentials, and shared runtime configuration.")
}

Rel(founder, ui, "Uses", "Browser")
Rel(ui, manager, "Starts conversations, loads history, and submits user turns")
Rel(manager, repos, "Reads and writes product data")
Rel(manager, router, "Classifies the seed idea and persists profile metadata")
Rel(manager, hybrid_extractor, "Extracts non-planner schema fields from user text")
Rel(manager, idea_extractor, "Builds BusinessIdea before planner startup")
Rel(manager, adapter, "Starts or resumes planner work per turn")
Rel(adapter, planner_graph, "Invokes planner graph and probes interrupt state")
Rel(adapter, projection, "Projects BusinessPlan into BusinessSchema snapshots")
Rel(adapter, checkpointer, "Uses shared PostgresSaver namespaces")
Rel(idea_extractor, llm, "Uses structured-output calls")
Rel(hybrid_extractor, llm, "Uses structured-output calls")
Rel(planner_graph, llm, "Uses reasoning and reply generation")
Rel(planner_graph, tavily, "Performs web search when enabled", "HTTPS")
Rel(projection, schema_models, "Validates projected output against BusinessSchema semantics")
Rel(idea_extractor, schema_models, "Creates validated BusinessIdea models")
Rel(planner_graph, schema_models, "Reads and validates BusinessPlan state")
Rel(config, adapter, "Provides caps and search configuration")
Rel(config, planner_graph, "Controls planner iterations and search gating")
Rel(repos, postgres, "Reads and writes public schema tables", "SQLAlchemy")
Rel(checkpointer, postgres, "Reads and writes langgraph checkpoint tables", "psycopg / PostgresSaver")
Rel(llm, openai, "Calls external model APIs in real mode", "HTTPS")

UpdateRelStyle(ui, manager, $offsetY="-20")
UpdateRelStyle(manager, repos, $offsetX="-85", $offsetY="25")
UpdateRelStyle(manager, adapter, $offsetX="55", $offsetY="-10")
UpdateRelStyle(manager, idea_extractor, $offsetX="20", $offsetY="25")
UpdateRelStyle(manager, hybrid_extractor, $offsetX="-20", $offsetY="-20")
UpdateRelStyle(adapter, planner_graph, $offsetX="60", $offsetY="-15")
UpdateRelStyle(adapter, projection, $offsetX="40", $offsetY="25")
UpdateRelStyle(planner_graph, tavily, $offsetX="40", $offsetY="-10")
UpdateRelStyle(repos, postgres, $offsetY="25")
UpdateRelStyle(checkpointer, postgres, $offsetX="40", $offsetY="-20")
```

## Why this component split

- `ConversationManager` remains the transactional seam, but it no longer owns question progression logic.
- `PlannerAdapter` is the critical integration boundary because it isolates interrupt/resume mechanics from the manager and the UI.
- `BusinessIdeaExtractor` and `SchemaProjection` are separate because they bracket the planner: one prepares planner input, the other translates planner output back into the product snapshot model.
- `BusinessSchemaExtractor` stays in the architecture because planner integration is explicitly hybrid, not a total extraction replacement.
- Checkpoint ownership is still separate from `public` persistence even though both conversation and planner flows share the same database and pool.
