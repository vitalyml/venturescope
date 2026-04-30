# VentureScope C4 comparison: current state vs planner integration

This document compares the two C4 sets in this repository:

- **Current state**: [`docs/c4/`](./README.md)
- **Assumed future state**: [`docs/c4/planner-integration/`](./planner-integration/README.md)

The goal is to show what changes architecturally if `.sisyphus/plans/planner-integration-opus.md` is implemented, while making clear which parts of the system stay stable.

## At a glance

| Area | Current state | Planner integration state |
|---|---|---|
| Primary conversation strategy | Deterministic profile-driven question loop | Planner-driven interrupt/resume loop |
| Main orchestration seam | `ConversationManager` + `conversation/graph.py` | `ConversationManager` + `planner/adapter.py` |
| Follow-up question source | Profile JSON `suggested_question_order` | Planner graph decisions plus `ask_user` interrupts |
| External services | OpenAI API, PostgreSQL | OpenAI API, PostgreSQL, optional Tavily API |
| Snapshot model | `BusinessSchema` | Still `BusinessSchema` |
| Intermediate working model | `ConversationState` with profile question index | `BusinessIdea` + `BusinessPlan` + planner checkpoint state |
| Extraction strategy | One main extraction flow tied to the conversation graph | Hybrid: keep `BusinessSchemaExtractor` for non-planner fields, planner fills plan fields |
| Checkpoint usage | Conversation graph only | Conversation flow plus planner flow, sharing the same PostgresSaver pool |

## What stays the same

Several architectural decisions remain stable across both diagram sets:

- VentureScope is still modeled as a single **Streamlit application** inside one product boundary.
- PostgreSQL is still one **database container** with two ownership domains:
  - `public` for product-facing persistence,
  - `langgraph` for workflow runtime state.
- `ConversationManager` still acts as the main **transactional orchestration seam** between UI behavior and persistence.
- `BusinessSchema` remains the **durable snapshot model** shown in the UI and persisted in `schema_snapshots`.
- The UI remains English-only and still interacts through one chat-oriented entrypoint in `src/venturescope/app.py`.

In other words, the planner integration is a workflow replacement inside the application, not a wholesale platform redesign.

## What changes at system-context level

In the current C4 system context, VentureScope has three essential relationships:

- founder/analyst,
- OpenAI API,
- PostgreSQL.

In the planner-integration context, a fourth relationship appears:

- **Tavily API**, as an optional planner search provider.

That change matters because it shifts VentureScope from a pure chat-and-extraction system to a system that can optionally gather external evidence during planning. The future-state system context also changes the product description from a profile-question interview to a planner-driven interrupt/resume interview.

## What changes at container level

At the container level, the shape stays deliberately conservative:

- one Streamlit application container,
- one PostgreSQL database container,
- external APIs around them.

What changes is the responsibility of the Streamlit application container.

### Current state container focus

The current container view emphasizes that the app:

- renders the UI,
- orchestrates turns,
- runs the LangGraph workflow,
- coordinates extraction and persistence.

### Planner-integration container focus

The future-state container view emphasizes that the app:

- orchestrates planner-driven turns,
- runs hybrid extraction,
- hosts a planner module under `src/venturescope/planner/`,
- manages interrupt/resume semantics.

So the container count does not increase, but the **responsibility density inside the application container** grows meaningfully.

## What changes at component level

This is where the biggest architectural difference appears.

### Current-state component model

The current component diagram is centered on:

- `ConversationManager`,
- `LangGraph workflow` in `conversation/graph.py`,
- `BusinessSchemaExtractor`,
- router,
- repositories,
- checkpointer,
- LLM client,
- schema/profile definitions.

The graph owns question progression, completion decisions, and reply composition.

### Planner-integration component model

The planner-integration component diagram replaces that center with a more layered planning architecture:

- `BusinessIdeaExtractor` prepares planner input,
- `PlannerAdapter` bridges the manager and the planner graph,
- `Planner graph` owns ReAct planning and `ask_user` interrupts,
- `SchemaProjection` converts `BusinessPlan` output back into `BusinessSchema`,
- `BusinessSchemaExtractor` remains, but only for hybrid non-planner fields,
- `Settings` becomes more visible because planner caps and search gating directly shape runtime behavior.

The most important architectural shift is that question progression is no longer modeled as a simple graph-local index over profile questions. Instead, planner state is split into:

- pre-flight idea understanding,
- planner working state,
- projected product snapshot state.

## What changes in runtime flow

The dynamic diagram changes from a linear graph turn to a start-or-resume planner turn.

### Current-state flow

The current dynamic flow is roughly:

1. persist user message,
2. invoke the conversation graph,
3. let the graph classify/extract/compose/advance,
4. persist reply and snapshot.

That flow is simple because one graph owns the whole turn logic.

### Planner-integration flow

The future-state dynamic flow becomes layered:

1. persist user message,
2. probe whether planner state is already awaiting user input,
3. run hybrid extraction for non-planner fields,
4. run pre-flight `BusinessIdea` extraction on planner startup,
5. start or resume the planner via `PlannerAdapter`,
6. let the planner graph reason, search, or interrupt,
7. project `BusinessPlan` into `BusinessSchema`,
8. persist the assistant reply and snapshot.

That flow introduces a new distinction between:

- **planner runtime state**, which remains checkpoint-owned,
- **product snapshot state**, which remains database-owned.

It also introduces a runtime branch that does not exist in the current flow: if required idea fields are missing, the system can ask explicitly for those missing inputs before full planner execution proceeds.

## Persistence comparison

The persistence boundary is intentionally similar in both architectures, but the planner version adds more nuance.

### Current state

- `public`: conversations, messages, schema snapshots
- `langgraph`: one conversation-oriented workflow state

### Planner integration

- `public`: still conversations, messages, schema snapshots
- `langgraph`: now stores both conversation-oriented and planner-oriented checkpoint state

The key point is that planner integration **does not move runtime state into `public`**. Instead, it reinforces the original ownership rule: runtime progression belongs in checkpoint storage, while durable product records belong in application tables.

## Why the planner integration is a significant change

This future-state C4 set represents more than just a new module. It changes the architecture in three important ways:

1. **Workflow control becomes adaptive.** The old model follows profile-defined question order; the new model follows planner decisions and interrupt/resume state.
2. **The system becomes hybrid.** It keeps existing extraction logic for some fields while letting the planner own other fields.
3. **The translation boundary becomes explicit.** `BusinessPlan` is not the persisted product model; it must be projected back into `BusinessSchema`.

That last point is especially important because it preserves product continuity for the UI and snapshots even while the interview engine changes substantially.

## Which C4 set to use

- Use **`docs/c4/`** when you want to describe the architecture that exists in the current checked-in system.
- Use **`docs/c4/planner-integration/`** when you want to discuss the target architecture implied by the planner integration plan.

If both need to be discussed together in design reviews, this comparison document should be the entrypoint and the individual diagram sets should be the supporting detail.
