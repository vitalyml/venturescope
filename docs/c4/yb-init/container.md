# VentureScope — C4 container view (yb-init)

```mermaid
C4Container
title VentureScope container diagram on branch yb-init

Person(founder, "Founder / analyst", "Uses the terminal workflow to explore a startup idea and answer follow-up questions.")
System_Ext(llm_provider, "LLM provider API", "External model service selected through LiteLLM.")
System_Ext(tavily, "Tavily API", "External web search service for evidence gathering.")

System_Boundary(venturescope_boundary, "VentureScope (yb-init)") {
    Container(cli_app, "CLI application", "Python 3.12, LangGraph, LiteLLM", "Runs the interactive planning workflow, performs web research, manages interrupt/resume prompts, and prints the final business plan JSON.")
}

Rel(founder, cli_app, "Uses", "Terminal / stdin + stdout")
Rel(cli_app, llm_provider, "Uses for planner decisions, evidence extraction, and reflection", "HTTPS")
Rel(cli_app, tavily, "Uses for web search over missing market inputs", "HTTPS")

UpdateRelStyle(founder, cli_app, $offsetY="-20")
UpdateRelStyle(cli_app, llm_provider, $offsetY="-30")
UpdateRelStyle(cli_app, tavily, $offsetY="20")
```

## Container responsibilities

### CLI application

- `yb/runner.py` drives end-to-end execution and handles interrupt/resume through a prompter abstraction backed by stdin.
- `yb/agent.py` compiles the LangGraph workflow, enforces iteration limits, validates extracted evidence, and decides whether to search, ask the user, reflect, or finish.
- `yb/search.py` performs Tavily queries with lightweight location-to-country hints.
- `yb/prompts.py`, `yb/schema.py`, and `yb/config.py` provide prompt construction, validated planning models, and runtime settings.

## Runtime constraints

- There is no separate persistence container on this branch: `compile_graph()` uses `MemorySaver`, so checkpoint state is process-local and disappears when the CLI exits.
- `tavily_api_key` is effectively required for the search path, while the active LLM provider depends on `model_name` and the matching provider key.
