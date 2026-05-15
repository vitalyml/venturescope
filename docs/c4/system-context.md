# VentureScope — system context

PlantUML source: [`system-context.puml`](./system-context.puml)

![VentureScope system context](./rendered/system-context.svg)

## Scope captured here

- `src/venturescope/app.py` is the user-facing system entrypoint.
- `src/venturescope/conversation/manager.py` is the product-facing turn orchestration boundary.
- `src/venturescope/conversation/graph.py` is the outer workflow that first resolves routing and then delegates iterative field collection to the planner.
- `src/venturescope/planner/agent.py` and `src/venturescope/planner/__init__.py` implement the nested planner subgraph.
- `src/venturescope/router/` is an internal subsystem used before planner-led collection starts.
- `src/venturescope/contracts/` defines the canonical `BusinessDocument` contract that planner, calculator, UI, and persistence all share.

## Important boundary notes

- The router and planner are internal parts of VentureScope, not external systems.
- The calculator is also internal. It is a pure module used from both planner code and the calculator tab.
- PostgreSQL is one external dependency, but VentureScope uses it through two explicit ownership domains: `public` and `langgraph`.
- Search providers are configuration-dependent. Some environments use fake/no-op behavior and do not contact them.
