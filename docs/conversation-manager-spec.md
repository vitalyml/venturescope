# Conversation Manager Technical Specification

## Overview

This document specifies the conversation-manager architecture for VentureScope.

The feature provides an English-only Streamlit chat that:

1. starts a conversation,
2. classifies the business idea into a profile using a stubbed router,
3. asks as many follow-up questions as needed,
4. extracts structured financial parameters into `BusinessSchema`,
5. persists chat history and schema snapshots in PostgreSQL, and
6. persists graph runtime state in LangGraph's native PostgreSQL checkpointer.

This specification is implementation-facing. It defines system boundaries, state ownership, interfaces, data flow, failure handling, and verification requirements.

## Goals

- Provide an English-only user experience for the entire conversation flow.
- Replace DB-rehydrated graph state with LangGraph native `PostgresSaver`.
- Remove the legacy 5-question cap and stop only when profile completeness is reached or question order is exhausted.
- Preserve durable product data in PostgreSQL for auditability, sidebar history, and snapshots.
- Support full resume after page reload and after process restart.
- Make conversation turns idempotent and safe against double-submit / rerun collisions.

## Non-goals

- Real routing or classification logic beyond `StubRouter` and `FixedRouter`.
- Computed metrics or financial projection generation.
- Authentication, multi-user tenancy, or access control.
- Streaming LLM tokens.
- Async application code.
- Russian-language UI, prompts, or error messages.

## System Context

The implementation is split across four main concerns:

- **UI layer**: Streamlit app in `src/venturescope/app.py`.
- **Conversation orchestration**: `ConversationManager` plus LangGraph state machine.
- **Application persistence**: SQLAlchemy models and repositories in the `public` schema.
- **Graph persistence**: LangGraph `PostgresSaver` in the dedicated `langgraph` schema.

## Technology Stack

- Python + Poetry
- Streamlit
- SQLAlchemy 2.x (sync)
- PostgreSQL 16
- Alembic
- psycopg3 + psycopg_pool
- LangGraph + `langgraph-checkpoint-postgres`
- LangChain OpenAI adapter
- Ruff + mypy + pytest + Playwright

## High-level Architecture

```mermaid
flowchart TD
    U[User] --> S[Streamlit UI]
    S --> M[ConversationManager]
    M --> R[Repositories]
    R --> P[(Postgres public schema)]

    M --> G[LangGraph StateGraph]
    G --> C[PostgresSaver]
    C --> L[(Postgres langgraph schema)]

    G --> E[BusinessSchemaExtractor]
    E --> LLM[LLMClient]

    G --> ROUTER[RouterProtocol]
```

## Component Responsibilities

### Streamlit UI

File: `src/venturescope/app.py`

Responsibilities:

- render the conversation history,
- create new conversations,
- select prior conversations from the sidebar,
- submit user messages,
- show English warnings and error banners,
- disable input while a turn is in flight,
- avoid duplicate submit on rerun using `client_message_id`.

The UI does not own conversation logic and does not manipulate graph state directly.

### ConversationManager

File: `src/venturescope/conversation/manager.py`

Responsibilities:

- create conversations,
- load history from application persistence,
- coordinate one user turn end-to-end,
- enforce idempotency and concurrent-submit protection,
- call the LangGraph pipeline,
- persist assistant replies and schema snapshots,
- mark turn status transitions,
- surface typed failure modes to the UI.

The manager is the transactional orchestration layer. It is not the graph state owner.

### LangGraph pipeline

Files:

- `src/venturescope/conversation/state.py`
- `src/venturescope/conversation/graph.py`
- `src/venturescope/conversation/checkpointer.py`

Responsibilities:

- own the runtime conversation state,
- classify if no profile has been chosen yet,
- extract structured parameters from the latest user reply,
- decide whether the flow is complete,
- compose the next assistant reply,
- advance or retry the current question.

### Repositories

Files:

- `src/venturescope/db/repositories.py`

Responsibilities:

- persist `Conversation`, `Message`, and `SchemaSnapshot`,
- assign monotonic message sequence numbers,
- enforce `client_message_id` idempotency,
- expose conversation history and latest snapshot,
- update turn status.

Repositories do not own graph state.

### BusinessSchemaExtractor

Files:

- `src/venturescope/extraction/models.py`
- `src/venturescope/extraction/merge.py`
- `src/venturescope/extraction/extractor.py`
- `src/venturescope/extraction/prompts.py`

Responsibilities:

- build English extraction prompts,
- parse sparse structured output from the LLM,
- deep-merge extracted fields into the prior schema,
- validate the merged result against `BusinessSchema`,
- produce English questions from profile terminology.

### LLM abstraction

Files:

- `src/venturescope/llm/client.py`
- `src/venturescope/llm/openai_client.py`
- `src/venturescope/llm/fake_client.py`
- `src/venturescope/llm/factory.py`

Responsibilities:

- provide a swappable completion / structured-output interface,
- support fake deterministic mode for tests and local development,
- isolate LangChain OpenAI wiring from business logic.

### Router abstraction

Files:

- `src/venturescope/router/protocol.py`
- `src/venturescope/router/stub.py`
- `src/venturescope/router/fixed.py`
- `src/venturescope/router/factory.py`

Responsibilities:

- provide a stable classification interface,
- allow non-LLM routing for deterministic tests,
- explicitly avoid implementing real routing in this phase.

## State Ownership Model

The architecture deliberately separates **product data** from **graph runtime state**.

### Public schema (`public`)

Owned by Alembic and SQLAlchemy.

Stores:

- `conversations`
- `messages`
- `schema_snapshots`

Purpose:

- history rendering,
- sidebar listing,
- audit trail,
- idempotency,
- per-turn status tracking,
- durable business-schema snapshots.

### LangGraph schema (`langgraph`)

Owned by `PostgresSaver.setup()`.

Stores:

- `checkpoints`
- `checkpoint_blobs`
- `checkpoint_writes`
- `checkpoint_migrations`

Purpose:

- runtime graph continuity,
- question index progression,
- retry flags,
- routed profile,
- prior schema working state,
- restart-safe graph execution state.

### In-memory / invocation input

Hydrated fresh per turn by the manager:

- `conversation_id`
- current message history for prompt context
- `last_user_message`

These are invocation inputs, not the canonical source of state progression.

## Canonical ConversationState

`ConversationState` is the authoritative graph state and is owned by the checkpointer.

Required fields:

```text
conversation_id: UUID
messages: list[Msg]
detected_profile: str | None
profile_questions: list[str]
current_question_index: int
prior_schema: dict
last_user_message: str | None
status: Literal["active", "finalized", "failed"]
routing_result: RoutingResult | None
assistant_reply: str | None
new_schema: dict | None
extraction_error: str | None
retry_current_question: bool
```

## Field Mapping for Extraction

`FIELD_TO_PATH` maps asked question names to `BusinessSchema` destinations.

```python
FIELD_TO_PATH = {
    "price_per_unit": "revenue_streams[0].price_per_unit",
    "units_per_month_initial": "revenue_streams[0].units_per_month_initial",
    "variable_cost_per_unit": "revenue_streams[0].variable_cost_per_unit",
    "founding_capital": "core.founding_capital",
    "team_size": "core.team_size",
    "opex_salaries_monthly": "core.opex_salaries_monthly",
    "opex_rent_utilities_monthly": "core.opex_rent_utilities_monthly",
    "capex_initial": "core.capex_initial",
    "monthly_churn_rate": "customer_dynamics.monthly_churn_rate",
    "acquisition_cost_per_customer": "customer_dynamics.acquisition_cost_per_customer",
    "customer_segment": None,
}
```

Notes:

- `customer_segment` is conversational-only and is never extracted into the schema.
- The mapping intentionally covers profile-specific fields such as `team_size` and `opex_rent_utilities_monthly`.

## Conversation Graph

The graph is linear and stateful.

```text
classify_if_needed
  -> extract_if_applicable
  -> decide_stop
  -> compose_reply
  -> advance
  -> END
```

### Node: `classify_if_needed`

- Input: `last_user_message`
- Behavior:
  - if `detected_profile is None`, call `router.classify(...)`
  - store `detected_profile`
  - load `profile_questions = suggested_question_order`
  - store routing metadata
- Otherwise, passthrough.

### Node: `extract_if_applicable`

- Runs only after at least one question has already been asked.
- Looks at `profile_questions[current_question_index - 1]` as the focus field.
- If the field is mapped to `None`, extraction is skipped.
- Otherwise, `BusinessSchemaExtractor.extract(...)` is called.
- On `ExtractionError`:
  - keep `new_schema = prior_schema`
  - set `extraction_error`
  - set `retry_current_question = True`

### Node: `decide_stop`

Finalizes the conversation when either condition holds:

1. all profile `critical_parameters` are filled in the schema, or
2. `current_question_index >= len(profile_questions)`.

There is no fixed cap on question count.

### Node: `compose_reply`

Produces English-only assistant text.

Branches:

- first turn after classification: acknowledge chosen profile and ask the first question,
- mid-flow: ask the next question,
- finalized: emit English profile summary,
- extraction soft-failure: prepend retry notice and re-ask.

### Node: `advance`

- increments `current_question_index` only when a new question was asked and `retry_current_question` is `False`.
- on soft extraction failure, the index does not advance.

## Turn Lifecycle

### Sequence

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit UI
    participant M as ConversationManager
    participant DB as Public schema
    participant G as LangGraph
    participant CP as PostgresSaver

    U->>UI: Submit message
    UI->>M: handle_user_message(conversation_id, text, client_message_id)
    M->>DB: append_user / idempotency / set processing
    M->>G: run_turn(state_in, thread_id)
    G->>CP: read prior checkpoint
    G->>CP: write updated checkpoint
    G-->>M: state_out
    M->>DB: append assistant message
    M->>DB: create snapshot if changed
    M->>DB: mark turn complete or failed
    M-->>UI: AssistantReply
    UI-->>U: Render updated history
```

### Detailed manager contract

1. open DB session,
2. append or deduplicate the user message,
3. reject concurrent active turns,
4. mark the turn `processing`,
5. release DB session before LLM/graph work,
6. invoke graph with `thread_id = str(conversation_id)`,
7. persist assistant output and snapshot,
8. mark the turn `complete` or `failed`,
9. return a compact `AssistantReply` DTO.

## Persistence Model

### `Conversation`

Fields:

- `id`
- `created_at`
- `updated_at`
- `status`
- `title`
- `detected_profile`
- `detected_profile_confidence`

Notably absent:

- `current_question_index`

That index is intentionally owned by the checkpointer.

### `Message`

Fields:

- `id`
- `conversation_id`
- `seq`
- `role`
- `content`
- `created_at`
- `client_message_id`
- `turn_status`
- `meta`

Important invariants:

- `(conversation_id, seq)` is unique.
- user messages may carry `client_message_id` for idempotency.
- assistant messages are always effectively `complete`.

### `SchemaSnapshot`

Fields:

- `id`
- `conversation_id`
- `message_id`
- `created_at`
- `business_schema`

Purpose:

- persist the full merged schema after a user turn,
- retain audit history,
- allow latest-snapshot loading for UI and debugging.

## Repository Contracts

### `ConversationRepo`

- `create()`
- `get(id)`
- `list_recent(limit=50)`
- `set_detected_profile(id, profile, confidence)`
- `set_status(id, status)`
- `set_title_if_empty(id, title)`

### `MessageRepo`

- `next_seq(conversation_id)`
- `append_user(conversation_id, content, client_message_id)`
- `append_assistant(conversation_id, content, meta=None)`
- `list_for(conversation_id)`
- `mark_turn_status(message_id, status, meta_patch=None)`
- `latest_user_turn_status(conversation_id)`

### `SnapshotRepo`

- `create(conversation_id, message_id, business_schema_json)`
- `latest(conversation_id)`

All repositories receive an explicit SQLAlchemy `Session` and do not create their own sessions.

## Idempotency and Concurrency Rules

The system must protect against:

- Streamlit reruns,
- double-clicking send,
- duplicate browser submissions,
- a second submit while the previous turn is still in progress.

Rules:

- `client_message_id` makes user message creation idempotent.
- if the same message already completed, return the cached assistant reply.
- if the same message is still `processing`, raise `TurnInProgressError`.
- if a newer user message is already `processing`, reject the new submit.

## Checkpointer Design

### Rationale

The graph runtime state must not be reconstructed from SQL rows on every submit.

The checkpointer exists to preserve:

- profile selection,
- next-question index,
- retry flags,
- partial schema working state,
- routing metadata,
- restart-safe graph continuity.

### Connection design

- build a dedicated psycopg connection pool,
- set `search_path` to `<langgraph_schema>, public` on each connection,
- create schema if missing,
- run `PostgresSaver.setup()` idempotently,
- compile the graph with `checkpointer=...`.

### Alembic coexistence

Alembic manages only the `public` schema.

Key safeguards:

- `include_schemas=False`
- explicit `include_object` filter to exclude non-public objects
- autogenerate drift check proving Alembic ignores `langgraph.*`

## Extraction Specification

### Request contract

`ExtractionRequest`:

- `idea_text`
- `profile_name`
- `focus_field`
- `prior_schema`

### Result contract

`ExtractionResult`:

- `partial_schema`
- `extraction_notes`
- `confidence`

### Merge semantics

The merge behavior is critical:

- nested dicts merge recursively,
- lists of dicts merge index-wise,
- scalar-only lists are wholesale replaced only when partial provides a non-null list,
- `None` never overwrites a prior non-null value,
- `Parameter`-shaped dicts merge field-by-field,
- merged output must validate as `BusinessSchema`.

### Prompt rules

- English only,
- output field names must remain canonical `BusinessSchema` field names,
- include numeric normalization examples,
- do not write into `ComputedMetrics`.

## Question Rendering

`PromptBuilder.build_question_text(profile, field_name)` is pure and non-LLM.

Inputs:

- profile JSON
- canonical field name

Output:

- English question string based on English `terminology`

Behavior:

- known fields use explicit templates,
- unknown fields fall back to a generic question,
- all profile `suggested_question_order` fields must render cleanly.

## Configuration Specification

Configuration lives in `src/venturescope/config.py` and `.env.example`.

Required settings:

- `VENTURESCOPE_DATABASE_URL`
- `VENTURESCOPE_OPENAI_MODEL`
- `VENTURESCOPE_OPENAI_TIMEOUT_S`
- `VENTURESCOPE_FAKE_LLM`
- `VENTURESCOPE_ROUTER`
- `VENTURESCOPE_LOG_LEVEL`
- `VENTURESCOPE_LANGGRAPH_SCHEMA`

Defaults:

- model: `gpt-4o-mini`
- timeout: `30.0`
- router: `stub`
- schema: `langgraph`
- fake LLM: `False`

Backward compatibility:

- still accept `OPENAI_API_KEY`

Restriction:

- no `pydantic-settings`
- no env access at import time

## UI Specification

### Sidebar

- `+ New chat` button
- recent conversations list
- conversation title + date display

### Main area

- app title: `VentureScope`
- auto-start a conversation if none is selected
- render full history using `st.chat_message`
- `st.chat_input("Your message")`

### Rerun safety

- cache manager, graph, and checkpointer pool with `@st.cache_resource`
- store only IDs and small transient UI flags in `st.session_state`
- avoid storing domain objects in session state

### UI error messages

- turn already in progress: English warning
- manager hard failure: English error banner
- DB unavailable: English error banner and `st.stop()`

## Error Handling Model

| Error case | Category | Persistence outcome | User-facing outcome |
|---|---|---|---|
| Invalid structured extraction output | Soft failure | turn remains `complete`, schema unchanged, retry flag set | English retry prefix and same question re-asked |
| LLM timeout | Hard failure after one retry | user message marked `failed` | English error banner |
| Unexpected graph/LLM exception | Hard failure | user message marked `failed` | English error banner |
| DB unavailable at app startup | Hard failure | no turn started | English DB unavailable banner |

Logging rules:

- log IDs, statuses, and error classes only,
- only the authorized LoggingLLMClient layer may emit full invocation details (prompts, responses, token usage),
- never emit full prompts, responses, or checkpoint payloads in other subsystems.

## Makefile and Operational Targets

Required targets:

- `help`
- `install`
- `lint`
- `lock`
- `db-up`
- `db-down`
- `db-reset`
- `migrate`
- `browsers`
- `test`
- `run`

Operational behavior:

- `make` defaults to `help`
- `run` depends on `db-up`
- `migrate` eventually runs both Alembic upgrade and checkpointer setup
- `test` does not implicitly start the DB

## Verification Requirements

### Per-task static gate

For Python-bearing tasks:

```bash
poetry run ruff check <changed paths>
poetry run ruff format --check <changed paths>
poetry run mypy <changed paths>
```

For non-Python artifact tasks:

- replace inapplicable legs with the tightest executable smoke/import/lint checks for the changed artifact,
- do not rely on unrelated repo-wide failures.

### Required test areas

- repo hygiene unblock (T0)
- dependency install smoke
- configuration loading
- Makefile and compose behavior
- SQLAlchemy model integrity
- repository idempotency and sequence correctness
- Alembic / checkpointer coexistence
- fake LLM and router abstractions
- extraction merge correctness
- graph behavior and no-cap progression
- manager orchestration and restart resume
- Streamlit app boot and DB-down behavior
- Playwright end-to-end smoke

### Final verification wave

Four approvals are required:

- plan compliance audit
- code quality review
- live agent QA
- scope fidelity check

## Success Criteria

The implementation is successful when all of the following are true:

1. the user can start the app with `make run`,
2. the user can describe a business idea in English,
3. the assistant replies in English,
4. follow-up questions continue until completeness or question exhaustion,
5. chat history is visible in the DB and UI,
6. reload resumes correctly,
7. process restart resumes correctly,
8. DB failure surfaces an English error banner,
9. fake mode supports full test execution without OpenAI,
10. all task and final verification gates pass.

## Related Documents

- Plan: `.sisyphus/plans/conversation-manager.md`
- ADR: `docs/adr/adr-0001-langgraph-checkpointer-canonical-conversation-state.md`
