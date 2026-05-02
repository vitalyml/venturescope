---
title: "ADR-0001: Use LangGraph PostgresSaver as the canonical owner of conversation graph state"
status: "Proposed"
date: "2026-04-24"
authors: "VentureScope maintainers"
tags: ["architecture", "decision", "langgraph", "postgres"]
supersedes: ""
superseded_by: ""
---

# ADR-0001: Use LangGraph PostgresSaver as the canonical owner of conversation graph state

## Status

**Proposed** | Accepted | Rejected | Superseded | Deprecated

## Context

The conversation manager must support a stateful interview flow across multiple user turns. The flow includes profile classification, question progression, schema extraction, retry-on-soft-failure behavior, and stop/finalization logic.

The system also needs:

- page reload resume,
- process restart resume,
- idempotent turn handling,
- durable chat history,
- strict separation between application persistence and workflow runtime state.

The earlier design direction relied on reconstructing graph state from SQL tables on each submit. That approach creates hidden coupling between product persistence and workflow execution semantics. It also makes restart continuity more fragile because the execution engine is no longer the system of record for its own state transitions.

The approved plan requires LangGraph native checkpointing instead.

## Decision

Use LangGraph `PostgresSaver` as the **canonical owner of conversation graph state**.

Application data remains in separate PostgreSQL tables under the `public` schema:

- `conversations`
- `messages`
- `schema_snapshots`

Graph execution state is stored by `PostgresSaver` in a dedicated `langgraph` schema.

The graph is compiled with a checkpointer and invoked with:

- `thread_id = str(conversation_id)`

The manager passes only per-turn input such as:

- `conversation_id`
- `messages`
- `last_user_message`

The following runtime fields are owned by the checkpointer rather than SQL tables:

- `detected_profile`
- `profile_questions`
- `current_question_index`
- `prior_schema`
- `routing_result`
- retry flags and per-turn graph outputs

`current_question_index` must not be persisted in the `conversations` table.

## Consequences

### Positive

- **POS-001**: LangGraph owns its own execution semantics, reducing impedance mismatch between workflow logic and storage.
- **POS-002**: Resume after page reload and process restart becomes a first-class capability rather than reconstructed behavior.
- **POS-003**: Application persistence remains focused on product concerns: history, audit, idempotency, and snapshots.
- **POS-004**: The design cleanly separates `public` application tables from `langgraph` workflow tables.
- **POS-005**: Retry behavior and no-cap question progression remain tied to the graph state machine, which is the correct abstraction layer.

### Negative

- **NEG-001**: The system now has two persistence domains in the same database, which increases operational and conceptual complexity.
- **NEG-002**: Alembic configuration must explicitly exclude `langgraph` tables to avoid migration drift.
- **NEG-003**: Debugging requires understanding both repository-managed SQL data and checkpointer-managed workflow state.
- **NEG-004**: The checkpointer pool must be configured carefully, including schema search path handling.

## Alternatives Considered

### Alternative 1: Rehydrate graph state from application SQL tables on every turn

- **ALT-001**: **Description**: Store profile, question index, and prior schema in application tables and rebuild graph state before each invocation.
- **ALT-002**: **Rejection Reason**: Rejected because it duplicates workflow state outside LangGraph, increases orchestration complexity, weakens restart semantics, and contradicts the approved requirement to use the native checkpointer.

### Alternative 2: Store everything only in the checkpointer and remove app-facing tables

- **ALT-003**: **Description**: Use `PostgresSaver` as the sole persistence mechanism for both runtime state and chat history.
- **ALT-004**: **Rejection Reason**: Rejected because the UI and product layer still need durable, queryable records for sidebar history, ordered messages, snapshots, idempotency, and auditability. Checkpoints are not an appropriate product-facing record model.

### Alternative 3: Use an in-memory checkpointer

- **ALT-005**: **Description**: Keep runtime state in memory and rely only on SQL tables for durable persistence.
- **ALT-006**: **Rejection Reason**: Rejected because it fails the restart-resume requirement and loses native workflow persistence guarantees.

## Implementation Notes

- **IMP-001**: Build a dedicated psycopg pool for the checkpointer with `autocommit=True` and `row_factory=dict_row`.
- **IMP-002**: Set `search_path` to `langgraph, public` on checked-out connections so `PostgresSaver` creates and uses its tables in the dedicated schema.
- **IMP-003**: Run `CREATE SCHEMA IF NOT EXISTS langgraph` before `PostgresSaver.setup()`.
- **IMP-004**: Extend `make migrate` so it performs Alembic upgrade and checkpointer setup in one operation.
- **IMP-005**: Keep Alembic limited to `public` via `include_schemas=False` and explicit filtering.
- **IMP-006**: Verify restart safety with a dedicated process-restart test.
- **IMP-007**: Keep `thread_id = str(conversation_id)` stable for the lifetime of a conversation.

## References

- **REF-001**: Plan: `.sisyphus/plans/conversation-manager.md`
- **REF-002**: Spec: `docs/conversation-manager.md`
- **REF-003**: LangGraph Postgres persistence guidance: `https://langchain-ai.github.io/langgraph/how-tos/persistence_postgres/`
- **REF-004**: LangGraph Postgres checkpoint reference: `https://reference.langchain.com/python/langgraph.checkpoint.postgres`
