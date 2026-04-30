# VentureScope — C4 component view (yb-init)

```mermaid
C4Component
title VentureScope component diagram (yb-init CLI application)

Person(founder, "Founder / analyst", "Uses the CLI in a terminal.")
System_Ext(llm_provider, "LLM provider API", "Model backend reached through LiteLLM.")
System_Ext(tavily, "Tavily API", "Web search backend for missing evidence.")

Container_Boundary(app_boundary, "CLI application") {
    Component(runner, "CLI runner", "yb/__main__.py and yb/runner.py", "Bootstraps the workflow, invokes the graph, handles interrupts via stdin, and prints final output.")
    Component(graph, "LangGraph workflow", "yb/agent.py", "Runs the plan → search / ask_user / reflect → observe / finish loop and owns runtime state transitions.")
    Component(llm_factory, "LiteLLM-backed LLM client", "yb/agent.py", "Builds structured-output and plain model calls, injects provider secrets, and applies rate limiting.")
    Component(memory, "MemorySaver checkpointer", "yb/agent.py", "Keeps interrupt/resume state only for the lifetime of the current process.")
    Component(search, "Tavily search adapter", "yb/search.py", "Executes location-aware searches and normalizes results into SearchResult models.")
    Component(prompts, "Prompt templates", "yb/prompts.py", "Builds planner, observer, user-answer, and reflector prompts.")
    Component(models, "Planning models", "yb/schema.py", "Defines BusinessIdea, BusinessPlan, FieldEvidence, PlannerDecision, Attempt, SearchResult, and State.")
    Component(config, "Settings", "yb/config.py", "Provides provider keys, model selection, iteration caps, and Tavily defaults.")
}

Rel(founder, runner, "Uses", "Terminal")
Rel(runner, graph, "Invokes and resumes the workflow")
Rel(runner, models, "Creates BusinessIdea input and reads final State")
Rel(graph, prompts, "Builds prompts for planning, observation, and reflection")
Rel(graph, llm_factory, "Uses for planner decisions and evidence extraction")
Rel(graph, search, "Calls when the planner chooses web research")
Rel(graph, models, "Reads and updates BusinessPlan and State")
Rel(graph, memory, "Reads and writes interrupt/resume state")
Rel(graph, config, "Uses iteration caps and checkpointer settings")
Rel(search, config, "Uses Tavily defaults and credentials")
Rel(llm_factory, config, "Uses provider selection, keys, and rate limits")
Rel(search, tavily, "Queries the web", "HTTPS")
Rel(llm_factory, llm_provider, "Calls external model APIs", "HTTPS")

UpdateRelStyle(runner, graph, $offsetY="-20")
UpdateRelStyle(graph, llm_factory, $offsetX="45", $offsetY="-25")
UpdateRelStyle(graph, search, $offsetX="50", $offsetY="20")
UpdateRelStyle(graph, memory, $offsetX="-55", $offsetY="-15")
UpdateRelStyle(search, tavily, $offsetX="30", $offsetY="-10")
UpdateRelStyle(llm_factory, llm_provider, $offsetX="35", $offsetY="-20")
```

## Why this component split

- `CLI runner` is separate because the terminal interrupt/resume loop is distinct from the graph’s decision logic.
- `LangGraph workflow` is the core orchestration component: it chooses actions, validates evidence, and updates the working plan state.
- The `LiteLLM-backed LLM client` is broken out because provider selection, secret injection, structured-output binding, and rate limiting are infrastructural concerns reused by multiple nodes.
- `Tavily search adapter`, `Prompt templates`, `Planning models`, and `Settings` stay separate because they define stable boundaries around external I/O, prompt construction, domain validation, and configuration.
- `MemorySaver checkpointer` is modeled explicitly because this branch has interruptible workflows but no durable persistence layer.
