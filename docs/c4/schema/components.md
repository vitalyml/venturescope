# VentureScope — C4 component view (schema branch)

```mermaid
C4Component
title VentureScope component diagram for latest origin/schema

Person(founder, "Founder / analyst", "Uses the VentureScope UI in a browser.")
System_Ext(openai, "OpenAI API", "LLM provider.")
ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "public tables plus langgraph checkpointer schema.")

Container_Boundary(app_boundary, "Streamlit application") {
    Component(ui, "Streamlit UI", "src/venturescope/app.py", "Renders chat history, queues prompts, restores input focus, and shows suggested answers.")
    Component(manager, "ConversationManager", "src/venturescope/conversation/manager.py", "Transactional facade that persists turns, invokes the graph, and writes assistant replies plus snapshots.")
    Component(graph, "Conversation graph", "src/venturescope/conversation/graph.py and state.py", "Runs LangGraph nodes over ConversationState and decides whether to route, extract, ask another question, or finalize.")
    Component(router_adapter, "SchemaDialogRouter adapter", "src/venturescope/conversation/router_adapter.py", "Bridges graph turns to router protocol objects like RouterTurn, RoutingResult, and profile confirmation state.")
    Component(router_runtime, "Router runtime", "src/venturescope/router/dialog.py and models.py", "Manages RouterSession, RouterQuestion, RouterResult, RouterResolution, QuestionKind, and tool-driven routing decisions.")
    Component(router_support, "Router evidence, prompts, tools, and profiles", "src/venturescope/router/evidence.py, prompts.py, tools.py, profiles.py", "Extracts RevenueEvidence, builds tool definitions including ask_open and submit_unresolved_answer, and loads RouterProfile / RouterProfileRouting data.")
    Component(extractor, "BusinessSchemaExtractor", "src/venturescope/extraction/extractor.py", "Builds structured prompts, deep-merges partial output, and revalidates the merged BusinessSchema.")
    Component(schema_models, "Schema models", "src/venturescope/schema/*.py", "Defines Parameter, ParameterStatus, GrowthPattern, BusinessSchema, CoreSchema, RevenueStream, CustomerDynamics, and ComputedMetrics.")
    Component(llm, "LLM abstraction", "src/venturescope/llm/*", "Provides complete(), structured(), complete_with_tools(), fake mode, and provider-specific adapters.")
    Component(repos, "Repositories", "src/venturescope/db/repositories.py", "Persists conversations, ordered messages, and schema snapshots in the public schema.")
    Component(checkpointer, "Checkpointer", "src/venturescope/conversation/checkpointer.py", "Persists graph-owned state in the langgraph schema and serializes router enums/results.")
}

Rel(founder, ui, "Uses", "Browser")
Rel(ui, manager, "Submits user turns and loads history")
Rel(manager, graph, "Invokes run_turn(thread_id)")
Rel(manager, repos, "Reads and writes public conversation data")
Rel(manager, checkpointer, "Uses cached graph/checkpointer resources")
Rel(graph, router_adapter, "Advances profile-selection flow")
Rel(graph, extractor, "Extracts and merges schema updates after answered profile questions")
Rel(graph, schema_models, "Uses FIELD_TO_PATH helpers and profile completeness checks")
Rel(router_adapter, router_runtime, "Starts / continues router dialog")
Rel(router_adapter, schema_models, "Loads profile confirmation display names from schema profile JSON")
Rel(router_runtime, router_support, "Uses RevenueEvidence, tool schemas, prompts, and profile context")
Rel(router_runtime, llm, "Requests tool-based router turns")
Rel(extractor, llm, "Requests structured extraction")
Rel(extractor, schema_models, "Validates merged BusinessSchema")
Rel(repos, postgres, "Reads and writes public schema rows", "SQLAlchemy")
Rel(checkpointer, postgres, "Reads and writes langgraph state", "psycopg / PostgresSaver")
Rel(llm, openai, "Calls model APIs in real mode", "HTTPS")

UpdateRelStyle(ui, manager, $offsetY="-20")
UpdateRelStyle(manager, graph, $offsetX="35", $offsetY="-15")
UpdateRelStyle(manager, repos, $offsetX="-80", $offsetY="25")
UpdateRelStyle(manager, checkpointer, $offsetX="70", $offsetY="25")
UpdateRelStyle(graph, router_adapter, $offsetX="45", $offsetY="-10")
UpdateRelStyle(graph, extractor, $offsetX="10", $offsetY="28")
UpdateRelStyle(router_adapter, router_runtime, $offsetX="55", $offsetY="-10")
UpdateRelStyle(router_runtime, router_support, $offsetX="45", $offsetY="25")
UpdateRelStyle(llm, openai, $offsetY="-25")
UpdateRelStyle(repos, postgres, $offsetY="25")
UpdateRelStyle(checkpointer, postgres, $offsetX="55", $offsetY="10")
```

## Concrete objects and logic captured here

- `ConversationState` carries `detected_profile`, `profile_questions`, `router_session`, `router_rationale`, `suggested_answers`, `new_schema`, and `retry_current_question`.
- `SchemaDialogRouter.advance()` returns a `RouterTurn` that can contain a `RoutingResult`, a follow-up question, or an unresolved outcome.
- `RouterSession`, `RouterQuestion`, `RouterStep`, `RouterResult`, `RouterResolution`, and `QuestionKind` are the active router protocol objects in `src/venturescope/router/models.py`.
- `RevenueEvidence` plus `extract_revenue_evidence()` gate routing so the agent cannot resolve a concrete profile before monetization is explicit.
- `build_tools()` now exposes five concrete tool contracts: `classify`, `ask_user`, `ask_open`, `submit_final_answer`, and `submit_unresolved_answer`.
- Agent-side profile scoring now flows through `classify.profile_scores`; `dialog.py` converts those scores into a normalized distribution and deterministic final profile set.
- `RouterProfile` and `RouterProfileRouting` load richer routing metadata from profile JSON, including `positive_signals`, `negative_signals`, `required_evidence`, and `default_clarifying_question`.
- `BusinessSchemaExtractor.extract()` performs `deep_merge()` and then validates the merged result against `BusinessSchema` before the graph can continue.

## Why this component split

- The branch’s main novelty is not just “a router exists”; it is the seam between `ConversationManager` / LangGraph and the newer router protocol via `SchemaDialogRouter`.
- Router evidence gating is shown separately because commits near the tip explicitly changed when classification and finalization are allowed.
- Schema models remain a distinct component because both routing metadata and extraction validation depend on them, but in different ways.
