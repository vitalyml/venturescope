# VentureScope C4 diagrams — schema branch

This directory contains a rebuilt C4 model for the latest fetched `origin/schema` branch.

The branch is no longer just a standalone router playground. At the current tip it combines the main Streamlit app, `ConversationManager`, LangGraph state, PostgreSQL persistence, `BusinessSchema` extraction, and a newer agentic router with profile confirmation and unresolved outcomes.

## Diagram set

- [System context](./system-context.md): external actors and systems around the latest `schema` branch runtime.
- [Container view](./container.md): the deployable/runtime building blocks for the latest `schema` branch.
- [Component view](./components.md): the concrete modules, classes, and contracts that drive routing, extraction, and persistence.
- [Dynamic view](./dynamic-turn.md): the representative flow from routing through confirmation into schema progression.

## Modeling notes

- These diagrams describe the latest fetched `origin/schema`, not the checked-in docs from that branch. The branch currently deletes `docs/c4/schema/`, so this directory is a reconstructed local doc set grounded in source code.
- The model is based on the fetched `origin/schema` tip that includes `src/venturescope/app.py`, `src/venturescope/conversation/router_adapter.py`, `src/venturescope/router/evidence.py`, agent-side profile scoring, `ask_open`, and unresolved router outcomes.
- The primary runtime entrypoint is `src/venturescope/app.py`, not `src/venturescope/router/app.py`. The router app and `src/venturescope/router/evaluator.py` remain real support entrypoints for manual checks and calibration.
- `src/venturescope/conversation/router_adapter.py` bridges the product conversation flow to the router package via `SchemaDialogRouter`, `RouterTurn`, and `RoutingResult`.
- The router package now exposes concrete protocol objects such as `RouterResolution`, `QuestionKind`, `RouterSession`, `RouterQuestion`, `RouterResult`, and `RevenueEvidence`.
- Schema profile JSON files still live under `src/venturescope/schema/profiles/`, but router-specific guidance now also exists in code through `RouterProfileRouting` and in `docs/schema-profile-notes.md` (which is explicitly not loaded by the application).
