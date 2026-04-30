# VentureScope — C4 system context (planner integration)

```mermaid
C4Context
title VentureScope system context with planner integration

Person(founder, "Founder / analyst", "Describes a startup idea, answers planner follow-up questions, and reviews the evolving business model in the chat UI.")
System_Ext(openai, "OpenAI API", "Provides structured extraction, BusinessIdea parsing, and planner reasoning in real mode.")
System_Ext(tavily, "Tavily API", "Provides optional web search evidence for the planner when planner search is enabled.")
System_Ext(postgres, "PostgreSQL", "Stores public product data and LangGraph checkpoints for both conversation and planner flows.")

System_Boundary(venturescope_boundary, "VentureScope") {
    System(venturescope, "VentureScope", "English-only Streamlit application for startup financial modeling with planner-driven interrupt/resume interviews.")
}

Rel_L(founder, venturescope, "Uses", "Browser")
Rel_U(venturescope, openai, "Requests extraction, idea parsing, and planner reasoning", "HTTPS")
Rel_R(venturescope, tavily, "Queries web search when enabled", "HTTPS")
Rel_D(venturescope, postgres, "Reads and writes product data and workflow state", "SQL / psycopg")

UpdateRelStyle(founder, venturescope, $offsetY="-20")
UpdateRelStyle(venturescope, openai, $offsetX="10", $offsetY="-30")
UpdateRelStyle(venturescope, tavily, $offsetY="-10")
UpdateRelStyle(venturescope, postgres, $offsetX="10", $offsetY="20")

UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

## Scope captured here

- `src/venturescope/app.py` remains the user-facing entrypoint.
- `src/venturescope/planner/` becomes a first-class internal module instead of an external branch artifact.
- `src/venturescope/conversation/checkpointer.py` still anchors persistence in PostgreSQL, now for both conversation and planner checkpoint namespaces.
- Tavily is part of the planner architecture only when `VENTURESCOPE_PLANNER_SEARCH_ENABLED=1`.
