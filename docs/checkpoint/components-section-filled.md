### Components

1. **Streamlit UI / `app.py`** — the user-facing entry point of the system. Renders the chat, sidebar history, progress/status panel, suggested answers, and calculator tab. Owns only presentation state: active conversation ID, queued prompt, turn-in-flight flags, and URL-based conversation switching. On submit, it passes the message to `ConversationManager`, streams progress callbacks from the outer graph, and re-renders the resulting assistant reply and updated state.

2. **ConversationManager** — orchestration layer of the conversation flow. Connects the user-facing chat interface with the workflow engine and persistence layer so that each user message is processed as one consistent end-to-end turn. Sits between the Streamlit UI, the SQL database, and the LangGraph-based conversation workflow. Keeps the separation between durable product state — SQL — and runtime workflow state — LangGraph checkpointer — coordinating the flow between them. Its execution core is the outer conversation graph in `conversation/graph.py`, a linear flow: `route_if_needed -> planner_step -> persist`. In short, the graph resolves profile routing, delegates field collection to the planner, and stores the updated schema state for the next turn. On user submission: persists the input message idempotently, prevents concurrent overlapping turns, prepares minimal state for the workflow, invokes this outer graph — profile routing → planner → state persistence — then writes the assistant response and any updated business-document snapshot back to the database, updates conversation status, and returns the final reply to the UI.

3. **Router** (`router/`) — the profile-classification subsystem. Takes the raw business idea and decides which revenue profile best fits it through an agent-controlled dialog. The router maintains its own `RouterSession`, which stores the agent message history, human-readable dialogue history, pending question, and latest profile distribution. Its working flow is iterative: the first user idea starts a router session; then the router agent chooses one of several tool actions — `classify`, `ask_user`, `ask_open`, `submit_final_answer`, or `submit_unresolved_answer`. If the agent calls `classify`, it emits `profile_scores`, which the controller normalizes into a percentage distribution and stores as the latest routing state. If the distribution is still not strong enough, or monetization evidence is missing, the router asks a clarifying question and waits for the user answer before running another agent step. Final profile selection is not taken directly from the agent text; it is derived deterministically from the latest normalized distribution. If the idea cannot be resolved into a concrete profile, the router returns an unresolved result with the reason and missing fields instead of forcing a classification. It enforces evidence gates throughout the flow: a concrete profile cannot be selected without explicit monetization evidence, and product category alone is never treated as sufficient proof. The outer conversation graph uses the router through `conversation/router_adapter.py`, which serializes router session state into the conversation checkpoint and adds profile-confirmation behavior for the chat flow.

4. **Planner** (`planner/`) — the iterative research-and-extraction component that takes a detected business profile and a short, free-text business idea and turns them into a filled business document containing raw financial inputs. It starts only after the router has selected a profile and runs under its own namespaced checkpointer thread, separate from the outer conversation state. Its working flow is cyclical: inspect the current schema, decide the next acquisition step, gather one piece of evidence, validate it, merge it into the document, and repeat until enough fields are filled or the iteration limit is reached. To do that, it can search the web, ask the user a targeted question, reflect on failed attempts, run the calculator as an in-loop validity check, or finish. Internally, this flow is implemented as the following nested LangGraph subgraph:

    ```mermaid
    flowchart TD
        START([START]) --> plan[plan]
        plan -->|LLM-chosen action| search[search]
        plan -->|LLM-chosen action| reflect[reflect]
        plan -->|LLM-chosen action| ask_user[ask_user]
        plan -->|LLM-chosen action| calculate[calculate]
        plan -->|LLM-chosen action| finish[finish]

        search --> observe[observe]
        observe --> plan
        search -. empty result .-> plan

        ask_user --> observe_user[observe_user]
        observe_user --> plan

        calculate --> plan
        reflect --> plan
        finish --> END([END])
    ```

    Within this flow, **`plan`** is the decision-maker: it builds a prompt from the idea, current schema, attempt history, notes, terminology, and critical parameters; asks the LLM for a structured decision; and applies policy guards such as capex sanity, currency-mismatch detection, calculation-attempt limits, and redirecting premature `ask_user` on web-sourceable fields.

    **`search` / `observe`** runs one web query with LLM query refinement, then extracts structured field evidence from the hits.

    **`ask_user` / `observe_user`** interrupts the graph with a question, then parses the returned answer into field evidence.

    **`calculate`** runs the deterministic calculator on the current schema; capped at 5 attempts per session.

    **`reflect`** writes plain-text strategy notes fed back into later prompts.

    **`finish`** terminates `done` — enough collected — or `aborted` — hit `max_iters` with gaps remaining.

    Evidence validation before any merge: low-confidence rejection, numeric-zero rejection, foreign-currency rejection for monetary fields, capex-relative sanity bounds. Failed merges are recorded as `no_data` attempts; a same-field re-ask after a failed attempt surfaces a soft-retry banner.

    Configuration is isolated in the planner's own settings object: `llm_model=gpt-5.4`, `llm_timeout_s=30`, `max_iters=50`, `max_attempts_per_field=3`, `max_calculation_attempts=5`; deliberately decoupled from app-wide LLM settings.

5. **Calculator engine** (`calculators/`) — deterministic financial modeling logic over an already filled business document. The current main implementation is `subscription_recurring.py`, which computes monthly cash-flow projections, runway, break-even, funding gap, minimum capital required, tornado sensitivity analysis, and Monte Carlo summaries for subscription-recurring businesses. It reads validated input parameters from `BusinessDocument`, applies strict input checks — currency consistency, non-negative values, component requirements, sanity thresholds — and writes only `computed.*` outputs back through contract-level patching as `SchemaActor.CALCULATOR`. It does not collect inputs itself and does not own conversation flow.

6. **Business document contract** (`contracts/`) — the canonical shared model layer for the business document used by router, planner, calculator, UI, and persistence. Its main object is `BusinessDocument`, a gradually filled Pydantic structure that contains profile selection, business assumptions, normalized input parameters, provenance, confidence metadata, and computed outputs. It explicitly does **not** store workflow state such as router sessions, retries, question indices, or assistant replies. The contracts module also defines `Parameter`, computed-metric types, patch models, revision semantics, and ownership rules for who may write which parts of the document.

7. **LLM client** (`llm/`) — abstraction boundary between application logic and the underlying language-model providers. The `LLMClient` protocol defines the contract for model interaction: free-text completion, structured extraction, tool-calling turns, grounded web search, URL-content extraction. Concrete implementations include `OpenAIClient`, `GeminiClient`, and `FakeLLMClient`. The factory in `llm/factory.py` selects the implementation based on runtime settings and wraps it in `LoggingLLMClient`, a transparent decorator that records one structured log entry per invocation: method, model name, conversation ID, duration, token usage, error class, sanitized previews of prompts and responses; secrets redacted, large payloads truncated. Used by the conversation graph, intake filtering, router logic, and planner-related search utilities.

8. **DB layer** (`db/`) — persistence layer; stores durable application state independently of the workflow engine and UI. Three main parts: engine and session configuration — `db/engine.py`; ORM model definitions — `db/models.py`; session-scoped repositories — `db/repositories.py`.

    Persistent entities:

    - `Conversation` — session-level metadata
    - `Message` — ordered chat history and turn status, idempotent via `client_message_id`
    - `SchemaSnapshot` — versioned business-document snapshots

    Repositories encapsulate the database operations used by the rest of the application — creating conversations, appending messages, updating statuses, retrieving the latest schema state. Used primarily by the `ConversationManager`; the rest of the system does not manipulate database rows directly.

9. **Checkpointer & serde** — the runtime-state persistence layer for LangGraph execution. `conversation/checkpointer.py` builds a dedicated Postgres-backed `PostgresSaver` pool with `search_path` set to `<langgraph_schema>, public`, keeping checkpoint tables isolated from the Alembic-managed `public` schema. `checkpoint_serde.py` provides the serializer allowlist for custom Pydantic and enum types such as router sessions, planner decisions, field evidence, planner state, and parameter statuses. Together, these pieces allow both the outer conversation graph and the planner subgraph to resume from saved runtime state without reconstructing graph internals from SQL history.

10. **Observability** (`observability/`) — centralized logging and telemetry layer. `observability/logging.py` configures Loguru sinks, routes stdlib logs through a single facade, and provides module-scoped structured loggers through `get_logger()`. The system logs structural metadata — conversation IDs, statuses, error classes, event names, durations — while detailed LLM payload logging is delegated exclusively to `LoggingLLMClient`. This keeps observability consistent across subsystems while limiting where sensitive prompt/response data can be emitted.

### Responsibility-zone boundaries worth calling out

- **Planner state vs. outer conversation state** — the planner owns its own iterative state: attempts, search results, internal decisions, decomposition progress, and interrupt history. That state lives in the checkpointer under a dedicated thread ID: `{conversation_id}:planner`. The outer conversation flow owns higher-level turn state: detected profile, router session, current assistant reply, suggested answers, overall status, and the latest schema passed between turns. It lives under the main conversation thread ID: `{conversation_id}`. The outer graph passes only a compact set of values into and out of the planner: business idea, prior schema, updated schema, question text, target field, and completion status.

- **Planner vs. calculator over the business document** — the planner gathers and validates raw inputs, one field at a time. It writes business assumptions and source-backed parameter values into the document, but does not write derived metrics. The calculator reads those inputs and writes only deterministic computed outputs under `computed.*`. This keeps input acquisition separate from financial computation: planner fills the document, calculator evaluates it.

- **SQL vs. checkpointer** — SQL stores durable product state visible to the user and needed for auditability: conversations, ordered messages, turn status, and schema snapshots. The checkpointer stores runtime execution state needed to continue workflow execution: router sessions, detected profile before final SQL write, planner progress, suggested answers, and intermediate graph state. The manager bridges the two: persist user message to SQL, release DB session, invoke checkpointer-backed graph, then persist assistant reply and updated snapshot back to SQL.

- **Business document vs. workflow/runtime state** — `BusinessDocument` stores business facts, assumptions, provenance, profile selection, and computed outputs. It must not store router sessions, retries, question indices, pending assistant replies, or hidden agent scratch state. Those belong to conversation state or planner state in the checkpointer. This keeps the document a clean business-data contract instead of turning it into an execution-state container.
