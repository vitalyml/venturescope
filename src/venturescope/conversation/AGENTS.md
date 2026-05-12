# CONVERSATION MODULE KNOWLEDGE

## OVERVIEW

`conversation/` is the orchestration boundary: SQL product persistence stays in `db/`, runtime workflow state stays in LangGraph `PostgresSaver`, and the planner subgraph owns iterative extraction.

## STRUCTURE

```text
conversation/
├── __init__.py             # facade exports
├── checkpointer.py         # psycopg pool + PostgresSaver construction
├── checkpointer_setup.py   # CLI module used by make migrate
├── graph.py                # linear outer LangGraph workflow
├── manager.py              # transactional turn orchestration
├── router_adapter.py       # bridge from router subsystem to ConversationState
└── state.py                # checkpointer-owned Pydantic state
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Change user-turn lifecycle | `manager.py` | Append/dedupe user, release DB, run graph, persist reply/snapshot. |
| Change graph steps | `graph.py` | Keep route -> planner -> persist unless ADR changes. |
| Change router integration | `router_adapter.py`, `graph.py` | Adapter stores router session payload in checkpointer state. |
| Change checkpoint setup | `checkpointer.py`, `checkpointer_setup.py` | Keep `search_path` as `<langgraph>, public`. |
| Change state fields | `state.py`, ADR-0001, ADR-0002 | State is checkpointer-owned; do not mirror into SQL casually. |
| Export public API | `__init__.py` | Keep facade exports selective. |

## STATE OWNERSHIP

- `public` tables own product data: conversations, ordered messages, snapshots, idempotency, turn status.
- `langgraph` tables own runtime state: detected profile, prior schema, router metadata, planner flags, suggested answers.
- Main graph invocation uses `thread_id = str(conversation_id)`.
- Planner subgraph uses `thread_id = f"{conversation_id}:planner"` and is not rebuilt from SQL history.
- Manager passes per-turn inputs only: `conversation_id`, ordered messages payload, `last_user_message`.

## TURN LIFECYCLE

1. Start/open SQLAlchemy session.
2. Append or dedupe user message by `client_message_id`.
3. Reject concurrent active turn.
4. Mark user turn `processing`.
5. Release DB session before graph/LLM work.
6. Invoke LangGraph with stable thread ID.
7. Persist assistant message and schema snapshot if changed.
8. Mark turn `complete` or `failed`.
9. Return compact `AssistantReply` to the UI.

## GRAPH SHAPE

```text
route_if_needed
  -> planner_step
  -> persist
  -> END
```

- `route_if_needed`: Starts/continues profile routing or records unresolved router outcomes.
- `planner_step`: Invokes planner subgraph to update schema or ask a targeted field question.
- `persist`: Copies planner output into conversation state for the next turn.
- Completion occurs when planner status is done or conversation status is finalized.

## ANTI-PATTERNS

- Do not rebuild graph state from SQL message history.
- Do not store legacy question-loop or extractor state in `Conversation` rows.
- Do not let repositories create sessions; callers pass explicit `Session` objects.
- Do not emit full prompts, responses, or checkpoint payloads in subsystems; only the authorized LoggingLLMClient layer may record detailed invocation data (including user messages). All other code logs IDs/status/error classes only.
- Do not skip `client_message_id` idempotency checks in UI or manager code.
- Do not create async variants without reworking Streamlit, SQLAlchemy, and LangGraph assumptions together.

## TESTS

- `tests/test_graph.py` covers graph behavior and planner skip/ask/finalize paths.
- `tests/test_manager.py` uses real Postgres/checkpointer plus fake LLM/router settings.
- `tests/test_router_session_checkpoint.py` validates router session serialization in checkpoints.
- Restart safety is tested by constructing fresh managers and reading existing checkpoint state.
