# VentureScope C4 diagrams — yb-init

This directory contains a historical C4 model for VentureScope as implemented on branch `yb-init`.

That branch centers the product around the `yb/` CLI workflow: a LangGraph-based planning agent that researches the web with Tavily, interrupts for targeted user answers, and returns a structured business plan in the terminal. The checked-in Streamlit app in `src/venturescope/app.py` is still only a minimal template at that point.

## Diagram set

- [System context](./system-context.md): the founder, the CLI product boundary, and the external APIs it depends on.
- [Container view](./container.md): the single runtime container and its external integrations on `yb-init`.
- [Component view](./components.md): the main internal modules inside the CLI application container.
- [Dynamic view](./dynamic-turn.md): the flow for one interactive planning cycle that combines web research and a user follow-up.

## Modeling notes

- These diagrams are retrospective documentation for branch `yb-init`, not a description of the later Streamlit conversation manager architecture.
- They are grounded in the branch files under `yb/` plus the minimal placeholder `src/venturescope/app.py` that still exists at that point.
- The primary system boundary is the CLI planning workflow in `yb/__main__.py`, `yb/runner.py`, and `yb/agent.py`.
- No database or durable checkpoint store is modeled here because `yb/agent.py` wires LangGraph to `MemorySaver`, so workflow state lives only for the lifetime of the process.
- The LLM dependency is modeled as a generic provider API because `yb/config.py` and `yb/agent.py` allow Mistral, OpenAI, or Anthropic through LiteLLM.
