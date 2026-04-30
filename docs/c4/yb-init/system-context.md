# VentureScope — C4 system context (yb-init)

```mermaid
C4Context
title VentureScope system context on branch yb-init

Person(founder, "Founder / analyst", "Runs the CLI, provides a startup idea, answers follow-up questions, and reviews the generated business plan.")
System_Ext(llm_provider, "LLM provider API", "Mistral, OpenAI, or Anthropic accessed via LiteLLM for planning, evidence extraction, and reflection.")
System_Ext(tavily, "Tavily API", "Provides web search evidence for missing pricing, cost, and demand inputs.")

System_Boundary(venturescope_boundary, "VentureScope (yb-init)") {
    System(venturescope, "VentureScope CLI agent", "English-first Python CLI for startup financial modeling that combines web research with interrupt-driven user questions.")
}

Rel_L(founder, venturescope, "Uses", "Terminal / stdin + stdout")
Rel_U(venturescope, llm_provider, "Requests planning, extraction, and reflection", "HTTPS")
Rel_R(venturescope, tavily, "Queries for missing business-plan inputs", "HTTPS")

UpdateRelStyle(founder, venturescope, $offsetY="-20")
UpdateRelStyle(venturescope, llm_provider, $offsetX="10", $offsetY="-30")
UpdateRelStyle(venturescope, tavily, $offsetX="10", $offsetY="20")

UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

## Scope captured here

- `yb/__main__.py` and `yb/runner.py` are the real user-facing entrypoints on this branch.
- `yb/agent.py` makes the product depend on both an external LLM provider and Tavily search.
- `src/venturescope/app.py` exists, but it is still a minimal Streamlit template rather than the primary product runtime.
- No persistent database is modeled because the branch keeps graph state in memory only.
