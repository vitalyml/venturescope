# VentureScope C4 diagrams — planner integration

This directory contains a second C4 model for VentureScope that assumes `.sisyphus/plans/planner-integration-opus.md` has been fully implemented.

It keeps the existing product boundary and persistence ownership model, but replaces the deterministic profile-question loop with a planner-driven interrupt/resume flow backed by a new `src/venturescope/planner/` module.

## Diagram set

- [System context](./system-context.md): external actors and services after planner integration.
- [Container view](./container.md): runtime containers and persistence domains with the planner in place.
- [Component view](./components.md): the main internal components inside the Streamlit application container.
- [Dynamic view](./dynamic-turn.md): the runtime flow for one planner-driven user turn.

## Modeling notes

- These diagrams are intentionally future-state documentation, not a description of the current checked-in code.
- They are grounded only in the existing architecture plus the explicit decisions in `.sisyphus/plans/planner-integration-opus.md`.
- The planner remains inside the Streamlit application boundary rather than becoming a separate deployed service.
- PostgreSQL remains one database container with two ownership domains: `public` for product data and `langgraph` for workflow runtime state.
- Tavily is modeled as an optional external dependency because planner search is gated by `VENTURESCOPE_PLANNER_SEARCH_ENABLED`.
