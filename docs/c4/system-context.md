# VentureScope — C4 system context

```mermaid
C4Context
title VentureScope system context

Person(founder, "Founder / analyst", "Describes a startup idea and answers follow-up questions in the chat UI.")
System_Ext(openai, "OpenAI API", "Provides completions and structured-output extraction for the real LLM mode.")
System_Ext(postgres, "PostgreSQL", "Stores product data in the public schema and LangGraph checkpoints in the langgraph schema.")

System_Boundary(venturescope_boundary, "VentureScope") {
    System(venturescope, "VentureScope", "English-only Streamlit application for explainable startup financial modeling interviews.")
}

Rel_L(founder, venturescope, "Uses", "Browser")
Rel_U(venturescope, openai, "Requests chat completions and structured extraction", "HTTPS")
Rel_D(venturescope, postgres, "Reads and writes conversation data and workflow state", "SQL / psycopg")

UpdateRelStyle(founder, venturescope, $offsetY="-20")
UpdateRelStyle(venturescope, openai, $offsetX="10", $offsetY="-30")
UpdateRelStyle(venturescope, postgres, $offsetX="10", $offsetY="20")

UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

## Scope captured here

- `src/venturescope/app.py` is the entrypoint for the user-facing system.
- `src/venturescope/llm/openai_client.py` makes VentureScope depend on the OpenAI API in real mode.
- `src/venturescope/db/` and `src/venturescope/conversation/checkpointer.py` make PostgreSQL a core external dependency.
