# Conversation Manager Architecture

The Conversation Manager is the core component responsible for orchestrating the dialogue between the user and the system. It leverages LangGraph for state management and PostgreSQL for persistence, ensuring a robust and resumable chat experience. By separating the operational graph state from the historical application data, the system achieves both complex dialogue logic and reliable audit trails.

## Overview and Principles

The system architecture follows a clear separation of concerns between graph-owned state (managed by LangGraph) and durable application data (managed by SQLAlchemy in a public schema). This approach is driven by the following design principles, as outlined in the [Conversation Manager Plan](../.sisyphus/plans/conversation-manager.md):

- **State Persistence**: Every turn is persisted to ensure that a conversation can be resumed exactly where it left off, even across process restarts.
- **Durable History**: User messages, assistant replies, and snapshots of extracted business data are stored in a relational format in the `public` schema.
- **Graph Autonomy**: LangGraph's internal state machine owns the complex branching and index logic, which is stored in a dedicated `langgraph` schema.
- **Idempotency**: All turn submissions are idempotent via client-side message IDs, preventing duplicate processing during UI reruns or network glitches.
- **Sync Architecture**: The entire stack operates synchronously to match Streamlit's execution model and simplify database transaction management.

## Component Diagram

The following diagram illustrates the relationship between the major architectural components:

```text
+------------------+          +------------------------+
|   Streamlit UI   | <------> |  ConversationManager   |
+------------------+          +-----------+------------+
                                          |
        +---------------------------------+---------------------------------+
        |                                 |                                 |
+-------v---------+             +---------v----------+            +---------v----------+
|    LangGraph    |             |    SQLAlchemy      |            |    LLM/Router/     |
| (State Machine) |             | (Durable Storage)  |            |     Extractor      |
+-------+---------+             +---------+----------+            +--------------------+
        |                                 |
        |      +-------------------+      |
        +----> |     PostgreSQL    | <----+
               +---------+---------+
                         |
        +----------------+----------------+
        |                                 |
+-------v---------+             +---------v----------+
|  Schema: public |             | Schema: langgraph  |
| (App Data)      |             | (Graph State)      |
+-----------------+             +--------------------+
```

## State Ownership Table

The following table provides a detailed breakdown of which component owns specific pieces of data and where that data is stored:

| Category | Field / Concept | Primary Owner | Storage Location | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Conversation Identity** | `conversation_id`, `title`, `status` | SQL Models | `public.conversations` | Defines basic identity and overall lifecycle state of a chat. |
| **Message History** | User/Assistant content, sequences | SQL Models | `public.messages` | Durable record of all interactions in the conversation. |
| **Graph Logic State** | `detected_profile`, `current_question_index`, `prior_schema` | LangGraph State | `langgraph.checkpoints` | Operational state needed by the state machine to decide the next action. |
| **Classification** | `routing_result`, `profile_questions` | LangGraph State | `langgraph.checkpoints` | Cached results from the router and the corresponding question set. |
| **Turn Context** | `last_user_message`, `assistant_reply`, `extraction_error` | LangGraph State | `langgraph.checkpoints` | Transient data for the current processing turn. |
| **Audit Snapshots** | `business_schema` (per turn) | SQL Models | `public.schema_snapshots` | Versioned history of the extracted business profile data. |

## Turn Lifecycle Sequence Detailed

The conversation flow follows a strict sequential lifecycle to ensure data consistency and idempotency:

1. **Submit**: UI calls `handle_user_message` with `conversation_id`, `text`, and `client_message_id`.
2. **Idempotency Check**: Manager checks if `client_message_id` already exists or if a turn is already `processing`.
3. **Persist User Message**: User message is written to `public.messages` with status `processing`.
4. **Invoke Graph**: Manager calls `run_turn` (LangGraph).
    - **Classify**: If `detected_profile` is missing, call Router to find the closest business profile match.
    - **Extract**: If answering a question, call LLM Extractor to update the internal `BusinessSchema` dictionary using deep-merge logic.
    - **Decide Stop**: Check if `critical_parameters` are filled or the `suggested_question_order` is exhausted.
    - **Compose Reply**: Generate the next assistant message via LLM based on the current context and next question.
    - **Advance**: Increment `current_question_index` and prepare the state for the next turn.
5. **Finalize Turn**:
    - Persist the Assistant's reply to the `public.messages` table.
    - Create a new entry in `public.schema_snapshots` if the `new_schema` has changed from the previous state.
    - Update the original User message status from `processing` to `complete`.
    - Commit the SQL transaction to make the changes permanent.

## Schema Coexistence Strategy

To maintain clean separation between application data and LangGraph internal state, the system uses two distinct PostgreSQL schemas. This prevents Alembic migrations from interfering with the internal LangGraph tables and vice versa.

1. **`public` schema**: Managed by Alembic. Contains `conversations`, `messages`, and `schema_snapshots`. Used for UI rendering, historical audit, and sidebars.
2. **`langgraph` schema**: Managed by `PostgresSaver`. Contains internal checkpoint tables. Used solely by the graph to resume state exactly where it left off.

This separation is enforced at the connection level by setting the `search_path` to `langgraph, public` for the checkpointer pool, while Alembic is configured with `include_schemas=False` and specific filters to only touch the `public` schema. This ensures that `alembic upgrade head` does not accidentally try to manage the tables created by `PostgresSaver.setup()`.

## Stopping Rules and Finalization

The conversation advances through the `suggested_question_order` defined in the business profile. It stops under two specific conditions:

1. **Completion**: All `critical_parameters` defined in the profile are successfully extracted into the `BusinessSchema`.
2. **Exhaustion**: The system reaches the end of the `suggested_question_order` list, even if some critical parameters are still missing.

When either condition is met, the graph moves to a `finalized` status. At this point, the `ConversationManager` marks the conversation status as `finalized` in the database, and a summary of all collected parameters is presented to the user in the final assistant message.

## Error Handling and Resilience

The system distinguishes between soft failures (LLM misinterpretations) and hard failures (infrastructure issues).

| Error Type | Scope | UI Behavior | Recovery Mechanism |
| :--- | :--- | :--- | :--- |
| **LLM Timeout** | Network/API | Automatic 1x retry in Manager. | Manager catches `LLMTimeoutError`, retries `run_turn` once. |
| **Extraction Error** | Parsing/LLM | Turn completes with "Soft" failure notice. | `extraction_error` set in state; Assistant re-asks the same question with a prompt. |
| **Database Error** | Infrastructure | English error banner; input remains disabled. | Turn marked `failed` in DB; state remains in checkpointer for retry. |
| **Race Condition** | Concurrent Submits | "Previous turn is still being prepared" message. | Idempotency guard via `client_message_id` and `turn_status` check. |

## Operational Runbook

### Database Maintenance
- **Schema Migrations**: Use `make migrate` to apply Alembic updates. This also triggers the checkpointer's `.setup()` method to ensure the `langgraph` schema is ready.
- **Wiping Data**: `make db-reset` will tear down the dev containers and delete the persistent volume, effectively wiping all history and state.

### Troubleshooting
- **Checkpointer Issues**: If the graph fails to resume, verify the `langgraph` schema tables exist and the `thread_id` (matches `conversation_id`) has entries in `langgraph.checkpoints`.
- **LLM Failures**: Check logs for `LLMError` or `LLMTimeoutError`. Ensure `OPENAI_API_KEY` is correctly set in `.env` if not using `VENTURESCOPE_FAKE_LLM=1`.
- **Idempotency Issues**: If a user is seeing race condition errors frequently, ensure the Streamlit frontend is correctly managing the "Send" button state and that `client_message_id` is unique per message submission.

## Implementation Details and File References

The Conversation Manager implementation is spread across several key modules in the `src/venturescope/` directory:

- **Graph Definition**: `src/venturescope/conversation/graph.py` contains the LangGraph node and edge definitions.
- **State Schema**: `src/venturescope/conversation/state.py` defines the Pydantic models for the graph state.
- **Checkpointer**: `src/venturescope/conversation/checkpointer.py` manages the connection pool and schema setup for `PostgresSaver`.
- **Durable Models**: `src/venturescope/db/models.py` defines the SQLAlchemy models for conversations and messages.
- **Repositories**: `src/venturescope/db/repositories.py` handles the low-level database operations for the application.
- **Manager Façade**: `src/venturescope/conversation/manager.py` provides the high-level API used by the Streamlit frontend.

## Known Non-Goals

- **Streaming**: Token-by-token streaming is not supported; assistant replies are returned only after the full turn completes.
- **Multi-tenancy**: The current implementation assumes an anonymous single-user environment. No authentication or user isolation is provided.
- **Computed Metrics**: While `BusinessSchema` is extracted, no derived financial projections or metrics are calculated within the conversation flow.
- **Async Execution**: The entire stack (Streamlit, SQLAlchemy, LangGraph) operates synchronously to simplify state management and concurrency.
- **Message Editing**: Once a message is sent and processed, it cannot be edited or deleted through the current interface.

## References and Further Reading

- **Configuration Documentation**: `src/venturescope/config.py` - Explains all available environment variables and settings.
- **Database Models Reference**: `src/venturescope/db/models.py` - Detailed descriptions of the SQL schema.
- **LangGraph Documentation**: Refer to the official LangGraph documentation for advanced state machine concepts used in `graph.py`.
- **SQLAlchemy Documentation**: Used for all database interactions in the repositories and models.


## Advanced Extraction and State Deep-Merging

The BusinessSchemaExtractor uses LLM structured output to populate the BusinessSchema. To prevent data loss during multi-turn extraction, the system employs a deep-merge strategy:
- **Partial Extraction**: Each turn focuses on the current question's field but allows the LLM to extract other fields if mentioned by the user.
- **Merge Logic**: New extracted values are merged into the prior_schema. If a field is already populated and the new extraction is null or empty, the existing value is preserved.
- **Validation**: Extracted data is validated against Pydantic models before being merged into the graph state.

## State Transitions and Node Logic

The LangGraph defined in graph.py consists of several discrete nodes, each with a specific responsibility:

### classify_if_needed
Executed at the start of the conversation. It takes the first user message and dispatches it to the Router. The result determines the detected_profile and loads the corresponding profile_questions.

### extract_if_applicable
Runs if a question was previously asked. It sends the user's response along with the current focus field to the BusinessSchemaExtractor. If extraction fails (e.g., the LLM cannot parse the input), it sets an extraction_error flag in the state.

### decide_stop
Evaluates the current new_schema against the profile's critical_parameters. If all critical fields are filled, or if the question list is exhausted, it transitions the state to finalized.

### compose_reply
Generates the text for the assistant's next message. If the state is finalized, it builds a summary. Otherwise, it asks the next question from the list. It also prepends a soft-failure notice if an extraction_error occurred.

### advance
The final node in each turn. It increments the current_question_index (unless a retry is triggered) and clears transient turn data like last_user_message to prepare the state for the next interaction.

## UI Integration and Session Management

The Streamlit UI communicates with the ConversationManager through a synchronous API. Key integration points include:

- **Sidebar History**: The UI calls list_conversations to populate the sidebar. Clicking a conversation triggers load_history, which rehydrates the UI with prior messages and snapshots.
- **Input Locking**: While a turn is processing, the Streamlit input widget is disabled to prevent concurrent submissions from the same session.
- **New Chat**: The "New Chat" button calls start_conversation, which creates a new database record. Note that it does not delete any existing checkpointer state, allowing users to return to old chats at any time.

## Deployment and Infrastructure Considerations

The Conversation Manager is designed to run within the VentureScope environment, which includes:

- **PostgreSQL 16**: The recommended database version for full compatibility with psycopg3 and langgraph-checkpoint-postgres.
- **Poetry**: Dependency management ensures all LangChain and LangGraph packages are correctly versioned.
- **Docker Compose**: The infra/compose/docker-compose.dev.yml file provides a pre-configured PostgreSQL instance for development and testing.

### Connectivity
The ConnectionPool managed by checkpointer.py is configured with sensible defaults for a high-concurrency environment, including min_size=1 and max_size=10. This ensures that even under heavy load, the system remains responsive without exhausting database connections.

### Security and Data Privacy
The ConversationManager is explicitly designed to keep sensitive user content out of system logs. Log entries include conversation IDs, message IDs, and transition statuses, but never the raw text of user messages or assistant replies.

## Troubleshooting Common Issues

### Graph State Desync
In rare cases where the SQL history and graph state become desynced (e.g., a crash between step 4 and 5 of the lifecycle), the system favors the SQL record for the UI display. Re-submitting the last message will usually reconcile the state as the handle_user_message logic will re-trigger the graph invocation.

### Schema Migration Failures
If make migrate fails, check if the langgraph schema already exists or if there are permission issues. The ensure_schema helper in checkpointer.py requires the database user to have CREATE permissions on the database.

## Future Extensibility

While currently focused on the business profile extraction, the architecture is extensible:
- **New Nodes**: Additional LangGraph nodes can be added to handle specialized logic like financial validation or market research.
- **Alternative Checkpointers**: The PostgresSaver can be replaced with other LangGraph checkpointers if the storage backend needs to change.
- **Metric Extraction**: Future versions could include a dedicated extraction node for the ComputedMetrics schema.

## References and Further Reading

- **Configuration Documentation**: src/venturescope/config.py - Explains all available environment variables and settings.
- **Database Models Reference**: src/venturescope/db/models.py - Detailed descriptions of the SQL schema.
- **LangGraph Documentation**: Refer to the official LangGraph documentation for advanced state machine concepts used in graph.py.
- **SQLAlchemy Documentation**: Used for all database interactions in the repositories and models.
