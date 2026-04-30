# VentureScope — C4 dynamic view for one interactive planning cycle (yb-init)

```mermaid
C4Dynamic
title VentureScope dynamic diagram for one yb-init planning cycle

Person(founder, "Founder / analyst", "Runs the CLI in a terminal.")
System_Ext(llm_provider, "LLM provider API", "External model backend used through LiteLLM.")
System_Ext(tavily, "Tavily API", "External search backend.")

Container_Boundary(app_boundary, "CLI application") {
    Component(runner, "CLI runner", "runner.py", "Starts the workflow and handles interrupts.")
    Component(graph, "LangGraph workflow", "agent.py", "Plans, searches, asks follow-up questions, and finishes.")
    Component(memory, "MemorySaver checkpointer", "agent.py", "Stores interrupt/resume state in memory.")
    Component(prompts, "Prompt templates", "prompts.py", "Builds planner and observer prompts.")
    Component(search, "Tavily search adapter", "search.py", "Fetches search results.")
    Component(llm, "LiteLLM-backed LLM client", "agent.py", "Handles structured-output and reflection calls.")
}

Rel(founder, runner, "1. Start the CLI run with a business idea")
Rel(runner, graph, "2. invoke(initial_state, thread_id)")
Rel(graph, memory, "3. Read or write workflow state for this process")
Rel(graph, prompts, "4. Build the planner prompt")
Rel(graph, llm, "5. Request a PlannerDecision")
Rel(llm, llm_provider, "6. Call the active provider", "HTTPS")
Rel(graph, search, "7. Run web search when the planner chooses search")
Rel(search, tavily, "8. Query for pricing / cost / demand evidence", "HTTPS")
Rel(graph, prompts, "9. Build the observer prompt for search results")
Rel(graph, llm, "10. Extract FieldEvidence from search or user text")
Rel(graph, runner, "11. Emit an interrupt payload when user input is needed")
Rel(runner, founder, "12. Print the follow-up question and collect stdin input")
Rel(runner, graph, "13. Resume with Command(resume=answer)")
Rel(graph, llm, "14. Reflect or finish after merging validated evidence")
Rel(graph, runner, "15. Return the final BusinessPlan and attempts log")
Rel(runner, founder, "16. Print the final JSON plan and summary")

UpdateRelStyle(founder, runner, $offsetY="-30")
UpdateRelStyle(runner, graph, $offsetY="-10")
UpdateRelStyle(graph, memory, $offsetX="-70", $offsetY="-20")
UpdateRelStyle(graph, llm, $offsetX="50", $offsetY="-20")
UpdateRelStyle(graph, search, $offsetX="50", $offsetY="15")
UpdateRelStyle(search, tavily, $offsetX="35", $offsetY="-10")
```

## Behavior emphasized here

- The runner, not the graph, owns terminal I/O and turns LangGraph interrupts into stdin questions.
- The graph may alternate between web research and direct user clarification before it can finish the plan.
- Search evidence and user answers both flow back through structured extraction before they update `BusinessPlan`.
- Checkpoint state exists only in `MemorySaver`, so resume works inside the same process but not across CLI restarts.
