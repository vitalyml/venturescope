# VentureScope — C4 system context (schema branch)

```mermaid
C4Context
title VentureScope system context for latest origin/schema

Person(founder, "Founder / analyst", "Starts chats, confirms routed profiles, and answers schema follow-up questions in the main VentureScope UI.")
System_Ext(openai, "OpenAI API", "LLM provider used for reply generation, router tool planning, structured extraction, and classifier-style calls.")
System_Ext(postgres, "PostgreSQL", "Stores product data in public tables and LangGraph runtime state in the langgraph schema.")

System_Boundary(venturescope_boundary, "VentureScope") {
    System(venturescope, "VentureScope schema branch", "Streamlit application for routing a business idea to a schema profile, confirming that choice with the user, and progressively extracting a validated BusinessSchema.")
}

Rel_L(founder, venturescope, "Uses", "Browser")
Rel_U(venturescope, openai, "Requests tool-driven router turns, extraction, and assistant replies", "HTTPS")
Rel_R(venturescope, postgres, "Reads and writes conversations, messages, snapshots, and checkpointer state", "SQL / PostgresSaver")

UpdateRelStyle(founder, venturescope, $offsetY="-20")
UpdateRelStyle(venturescope, openai, $offsetX="15", $offsetY="-25")
UpdateRelStyle(venturescope, postgres, $offsetY="10")

UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

## Scope captured here

- `src/venturescope/app.py` is the primary product entrypoint. It builds the cached manager, renders history, queues prompts, and surfaces suggested answers.
- `src/venturescope/conversation/manager.py` and `src/venturescope/conversation/graph.py` are the orchestration core: user turns become persisted messages plus LangGraph-driven state transitions.
- `src/venturescope/conversation/router_adapter.py` integrates the newer router protocol into the graph and adds profile confirmation through `_AWAITING_CONFIRMATION`, `RouterTurn`, and `RoutingResult`.
- `src/venturescope/router/` contains the agentic router runtime: `RouterSession`, `RouterResolution`, `QuestionKind`, `RevenueEvidence`, `ask_open`, `submit_unresolved_answer`, and agent-side profile scoring.
- `src/venturescope/schema/` defines the validated financial contract: `Parameter`, `BusinessSchema`, `CoreSchema`, `RevenueStream`, `CustomerDynamics`, and `ComputedMetrics`.
- `docs/schema-profile-notes.md` exists on the branch but is documentation only; runtime profile loading comes from `src/venturescope/schema/profiles/*.json` and `src/venturescope/router/profiles.py`.
