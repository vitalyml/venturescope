# VentureScope — C4 system context

```mermaid
C4Context
title VentureScope system context

Person(founder, "Founder / analyst", "Describes a startup idea, answers routing and schema questions, and reviews the resulting profile summary.")
System_Ext(openai, "OpenAI API", "Provides completions, structured outputs, tool-call turns, and classifier logprobs when fake mode is disabled.")
System_Ext(postgres, "PostgreSQL", "Stores product data in public tables and LangGraph checkpoints in the langgraph schema.")

System_Boundary(venturescope_boundary, "VentureScope") {
    System(venturescope, "VentureScope", "English-only Streamlit interview app that routes a business idea to a revenue profile and collects structured startup inputs.")
}

Rel_L(founder, venturescope, "Uses", "Browser")
Rel_U(venturescope, openai, "Uses for router turns, classifier scoring, extraction, and reply generation", "HTTPS")
Rel_D(venturescope, postgres, "Reads and writes conversations, snapshots, and checkpoint state", "SQLAlchemy + psycopg")

UpdateRelStyle(founder, venturescope, $offsetY="-20")
UpdateRelStyle(venturescope, openai, $offsetX="10", $offsetY="-30")
UpdateRelStyle(venturescope, postgres, $offsetX="10", $offsetY="20")

UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

## Scope captured here

- `src/venturescope/app.py` is the entrypoint for the user-facing system.
- `src/venturescope/conversation/manager.py` and
  `src/venturescope/conversation/graph.py` implement the interview flow.
- `src/venturescope/conversation/router_adapter.py`, `src/venturescope/router/`,
  and `src/venturescope/llm/openai_client.py` make the OpenAI API a core
  runtime dependency in real mode.
- `src/venturescope/db/` and
  `src/venturescope/conversation/checkpointer.py` make PostgreSQL a core
  external dependency.
