# VentureScope C4 diagrams — schema branch

This directory contains a C4 model for the architecture represented by the remote branch `origin/schema`, documented from git-ref snapshots only and created without switching away from the current branch.

That branch represents an earlier VentureScope architecture centered on a router-testing workflow and the foundational business schema model, before the later conversation-manager and PostgreSQL-backed runtime were introduced.

## Diagram set

- [System context](./system-context.md): external actors and services in the schema branch architecture.
- [Container view](./container.md): the major runtime building blocks in the schema branch.
- [Component view](./components.md): the main internal modules inside the router-oriented application container.
- [Dynamic view](./dynamic-turn.md): the runtime flow for one router dialog turn.

## Modeling notes

- These diagrams describe `origin/schema`, not the current checked-in branch.
- The architecture is grounded in `git show origin/schema:<path>` snapshots and a read-only branch-mapping pass.
- This branch has no database-backed conversation persistence layer; state is modeled as in-memory router session state plus Streamlit session state.
- The system is centered on router evaluation and schema modeling rather than on a full conversation manager.
