# VentureScope — container view

PlantUML source: [`container.puml`](./container.puml)

![VentureScope container view](./rendered/container.svg)

## Container responsibilities

### Streamlit application

- `src/venturescope/app.py` handles the browser UI, sidebar history, URL-based conversation restore, suggested answers, live progress status, the sidebar settings view, and calculator-tab mounting.
- `src/venturescope/conversation/manager.py` owns the transactional turn lifecycle, duplicate-submit handling, read-side history APIs, and assistant reply / snapshot persistence.
- `src/venturescope/conversation/graph.py` plus `src/venturescope/conversation/state.py` run the checkpoint-backed outer workflow:
  `route_if_needed -> planner_step -> persist`.
- `src/venturescope/conversation/router_adapter.py` bridges the conversation workflow to the standalone router dialog and adds profile confirmation plus fixed-profile routing.
- `src/venturescope/router/` contains the standalone agentic routing subsystem: tool-calling dialog control, profile-score normalization, monetization evidence gates, and unresolved outcomes.
- `src/venturescope/planner/` contains the nested planner graph used after profile detection. It owns field acquisition order, question interrupts, evidence validation, and calculator triggering.
- `src/venturescope/search/` contains the top-level search subagent used by planner nodes for grounded search, page fetch/extraction, map-reduce synthesis, and cache-aware evidence lookup.
- `src/venturescope/contracts/` provides the canonical `BusinessDocument` and patching primitives. `src/venturescope/schema/` remains the compatibility and profile-definition layer.
- `src/venturescope/calculators/` provides deterministic financial calculations, currently end-to-end for the subscription/recurring model, reused by both the planner and the calculator UI in `src/venturescope/ui/`.
- `src/venturescope/ui/settings_panel.py` exposes session-scoped search runtime overrides that the planner passes into `search_field()` as `SearchBudget`.
- `src/venturescope/observability/logging.py` centralizes console/file logging and stdlib interception.

### PostgreSQL database

- `public` stores `conversations`, `messages`, `schema_snapshots`, and `search_cache` from `src/venturescope/db/models.py`.
- `langgraph` stores checkpoint tables created through `PostgresSaver.setup()` and accessed via `src/venturescope/conversation/checkpointer.py`.
- The same checkpointer infrastructure persists two logical workflow threads per conversation:
  - outer conversation thread: `str(conversation_id)`
  - planner subgraph thread: `f"{conversation_id}:planner"`
- The checkpointer sets `search_path` to `<langgraph>, public`, keeping workflow state separate from Alembic-managed product tables.

## Why there are only two containers

- The planner, router, calculator, and logging subsystems are not independently deployed services.
- The search subagent and sidebar settings panel are also internal parts of the same Streamlit deployment unit.
- Browser smoke tests and Docker Compose files support the single-app deployment model rather than introducing extra runtime containers beyond Postgres.
- OpenAI-compatible model APIs, Gemini grounding, public websites fetched during search, and PostgreSQL are the external runtime systems the current codebase integrates with.
