# VentureScope — C4 system context

```mermaid
C4Context
title VentureScope system context

Person(founder, "Founder / analyst", "Describes a business idea, answers router and planner questions, and reviews the resulting profile and collected raw business inputs.")
System_Ext(openai, "OpenAI API", "Provides LLM completions, structured outputs, tool-call turns, and classifier logprobs in real mode.")
System_Ext(postgres, "PostgreSQL", "Stores product data in public tables and LangGraph checkpoints in the langgraph schema.")

System_Boundary(venturescope_boundary, "VentureScope") {
    System(venturescope, "VentureScope", "English-only Streamlit interview application that routes a startup idea to a revenue profile and iteratively collects raw BusinessSchema inputs through a checkpointed outer graph and planner subgraph.")
}

Rel_L(founder, venturescope, "Uses", "Browser")
Rel_U(venturescope, openai, "Uses for router reasoning, router classifier scoring, planner decisions, planner answer parsing, and real-mode model calls", "HTTPS")
Rel_D(venturescope, postgres, "Reads and writes conversations, messages, snapshots, and checkpoint state", "SQLAlchemy + psycopg / PostgresSaver")

UpdateRelStyle(founder, venturescope, $offsetY="-20")
UpdateRelStyle(venturescope, openai, $offsetX="10", $offsetY="-30")
UpdateRelStyle(venturescope, postgres, $offsetX="10", $offsetY="20")

UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

## Scope captured here

- `src/venturescope/app.py` is the user-facing entrypoint for the system.
- `src/venturescope/conversation/manager.py` coordinates one chat turn at the
  product boundary.
- `src/venturescope/conversation/graph.py` is the outer LangGraph workflow that
  first routes and then delegates business-input collection to the planner.
- `src/venturescope/planner/agent.py` and `src/venturescope/planner/__init__.py`
  implement the nested planner subgraph that owns iterative field collection.
- `src/venturescope/conversation/router_adapter.py` and `src/venturescope/router/`
  make profile selection a conversation-stage concern before planner-driven
  schema collection begins.
- `src/venturescope/db/` and
  `src/venturescope/conversation/checkpointer.py` make PostgreSQL a core
  external dependency for both product persistence and workflow continuity.

## Important boundary notes

- The router module is part of the VentureScope system, not an external system.
  Only the model provider and the database are external dependencies.
- The planner is also internal. It is a nested workflow inside the application,
  not a separate deployable service.
- The system boundary includes both persistence domains even though they share a
  single PostgreSQL instance.
