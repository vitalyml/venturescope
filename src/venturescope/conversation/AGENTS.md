# CONVERSATION MODULE KNOWLEDGE

## OVERVIEW

`conversation/` is the orchestration boundary: SQL product persistence stays in `db/`, runtime workflow state stays in LangGraph `PostgresSaver`.

## STRUCTURE

```text
conversation/
├── __init__.py             # facade exports
├── checkpointer.py         # psycopg pool + PostgresSaver construction
├── checkpointer_setup.py   # CLI module used by make migrate
├── graph.py                # LangGraph workflow nodes
├── manager.py              # transactional turn orchestration
└── state.py                # checkpointer-owned Pydantic state
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Change user-turn lifecycle | `manager.py` | Append/dedupe user, release DB, run graph, persist reply/snapshot. |
| Change graph steps | `graph.py` | Node order is linear and explicit. |
| Change checkpoint setup | `checkpointer.py`, `checkpointer_setup.py` | Keep `search_path` as `<langgraph>, public`. |
| Change state fields | `state.py`, ADR-0001 | State is checkpointer-owned; do not mirror into SQL casually. |
| Export public API | `__init__.py` | Keep facade exports selective. |

## STATE OWNERSHIP

- `public` tables own product data: conversations, ordered messages, snapshots, idempotency, turn status.
- `langgraph` tables own runtime state: detected profile, question index, prior schema, retry flags, routing metadata.
- Graph invocation uses `thread_id = str(conversation_id)` for checkpoint continuity.
- Manager passes per-turn inputs only: `conversation_id`, `messages`, `last_user_message`.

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
classify_if_needed
  -> extract_if_applicable
  -> decide_stop
  -> compose_reply
  -> advance
  -> END
```

- Soft extraction failures keep `prior_schema`, set retry state, and re-ask the same question.
- Completion occurs when profile critical parameters are filled or question order is exhausted.
- There is no fixed five-question cap.

## ANTI-PATTERNS

- Do not rebuild graph state from SQL message history.
- Do not store `current_question_index` in `Conversation`.
- Do not let repositories create sessions; callers pass explicit `Session` objects.
- Do not log raw user messages, prompts, or checkpoint payloads.
- Do not skip `client_message_id` idempotency checks in UI or manager code.
- Do not create async variants without reworking Streamlit, SQLAlchemy, and LangGraph assumptions together.

## TESTS

- `tests/test_graph.py` covers graph behavior and extraction skip paths.
- `tests/test_manager.py` uses real Postgres/checkpointer plus fake LLM/fixed router.
- Restart safety is tested by constructing a fresh manager and reading existing checkpoint state.
