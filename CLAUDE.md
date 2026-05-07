# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Python / Poetry setup

System Python is 3.11; project requires 3.12. Poetry 2.4.0 is installed at `~/.local/bin/poetry` (not in PATH by default). Always prefix commands with `PATH="/usr/local/opt/python@3.12/bin:$PATH"` or add that to shell profile.

```bash
# Run any script
PATH="/usr/local/opt/python@3.12/bin:$PATH" poetry run python <script>

# Notebooks as .py scripts
PATH="/usr/local/opt/python@3.12/bin:$PATH" MPLBACKEND=Agg poetry run python notebooks/contracts/fit_demo.py
```

If `poetry` is not found, use `~/.local/bin/poetry` explicitly. Python 3.12.2 is at `/usr/local/opt/python@3.12/bin/python3.12`.

## Jupyter notebooks

Do not inspect or edit raw `.ipynb` JSON unless explicitly requested.

For notebook work, use the paired Jupytext `.py:percent` file as the source of truth.

When changing a notebook:
1. Edit the paired `.py` file.
2. Keep cell boundaries as `# %%`.
3. Run `poetry run jupytext --sync path/to/notebook.py` only after checking that overwriting notebook outputs is acceptable.
4. Do not commit notebook outputs unless explicitly requested.

Avoid loading large outputs, base64 images, widget state, execution counts, and notebook metadata into context.

If reusable logic grows beyond a few cells, move it into a regular `.py` module and keep the notebook thin.

When runtime execution is needed, use the Jupyter MCP server connected to the live Jupyter kernel.

Use Jupyter MCP for running cells, inspecting outputs, and debugging execution errors.

Do not use Jupyter MCP as a reason to edit raw `.ipynb` JSON. Source edits still belong in the paired `.py:percent` file.

## code-review-graph usage

Use code-review-graph before broad file reads, but avoid full architecture overview by default.

Preferred flow:
1. Use get_minimal_context for the current task.
2. Use query_graph for specific modules/classes/functions.
3. Use detail_level="minimal" by default.
4. Do not call get_architecture_overview unless explicitly requested.
5. If a graph tool returns a large JSON file, inspect it with jq/python and summarize only relevant slices.

When exploring the codebase, prefer lightweight code-review-graph tools:
- graph stats for sanity check
- communities for top-level module clusters
- targeted graph queries for specific files, symbols, importers, and dependencies

Avoid broad architecture overview unless explicitly needed.

If graph search gives empty or ambiguous results, use shell only for a targeted fallback.
Do not use broad grep/find unless the graph cannot identify relevant files.

## Commands

```bash
make install      # poetry install --with dev
make lint         # ruff check, ruff format --check, mypy src
make test         # pytest -q  (integration tests also need db-up + migrate)
make e2e          # Playwright smoke tests vs live Streamlit + Postgres (needs make browsers first)
make run          # start dev Postgres, then Streamlit on :8501
make db-up        # start dev Postgres container
make migrate      # Alembic public-schema upgrade + LangGraph checkpointer setup
make db-reset     # wipe Postgres volume
make lock         # regenerate poetry.lock
```

Single test file: `poetry run pytest tests/test_manager.py -q`

Router interactive CLI: `poetry run venturescope-router`
Router calibration eval: `poetry run venturescope-router-eval`

Use `poetry run ...` for all Python execution — direct `python` is not idiomatic here.

---

## Overall architecture

```text
User browser
  └─ Streamlit (app.py)
       └─ ConversationManager          ← single facade the UI calls
            ├─ LangGraph StateGraph    ← 5-node graph, checkpointer-backed
            │    ├─ SchemaDialogRouter ← delegates to router/
            │    ├─ BusinessSchemaExtractor ← delegates to extraction/
            │    └─ LLMClient          ← delegates to llm/
            ├─ SQLAlchemy repos        ← public schema (db/)
            └─ LangGraph PostgresSaver ← langgraph schema (checkpointer)
```

## Codebase navigation

Before reading files broadly, use code-review-graph MCP.

**Turn lifecycle** (`ConversationManager.handle_user_message`):
1. Persist user message idempotently; reject if a different turn is still `processing`.
2. Release the SQLAlchemy session.
3. Invoke the LangGraph graph (`run_turn`); on `LLMTimeoutError` retry once.
4. Write assistant reply + optional schema snapshot + turn status in one new transaction.

**State ownership** — two storages, never merged:
- **LangGraph checkpointer** (`langgraph` schema): `detected_profile`, `current_question_index`, `profile_questions`, `prior_schema`, `router_session`, `router_rationale`, `suggested_answers`. Read from checkpointer via `thread_id = str(conversation_id)`.
- **SQLAlchemy public schema**: `Conversation`, `Message`, `SchemaSnapshot`. Durable product-facing records only.

**Idempotency**: `client_message_id` unique index on `messages` prevents duplicate user rows; `turn_in_progress` check prevents racing submits.

---

## Navigation

| Task | Location |
|---|---|
| Change chat / turn flow | `conversation/graph.py` |
| Change off-topic guard / intake classification | `conversation/intake.py` |
| Change turn persistence or idempotency | `conversation/manager.py`, `db/repositories.py` |
| Change DB schema | `db/models.py`, `alembic/` |
| Change business document contract | `src/venturescope/contracts/IMPLEMENTATION.md`, `docs/adr/adr-0002-business-document-contracts.md` |
| Change extraction logic or prompts | `extraction/` |
| Change schema fields | `contracts/` first; `schema/` is a compatibility re-export layer |
| Change profile JSON | `schema/profiles/` |
| Change routing / classifier | `router/` |
| Change LLM behaviour | `llm/` |
| Add config variable | `config.py`, `.env.example` |
| Browser smoke tests | `tests/e2e/` |
| Architecture decision records | `docs/adr/` |

**Key symbols:**

| Symbol | File | Role |
|---|---|---|
| `ConversationManager` | `conversation/manager.py` | Only class the UI imports; owns transaction choreography |
| `build_graph` / `run_turn` | `conversation/graph.py` | LangGraph state machine and invocation wrapper |
| `ConversationState` | `conversation/state.py` | Checkpointer-owned runtime state |
| `Conversation`, `Message`, `SchemaSnapshot` | `db/models.py` | SQL ORM for product-facing records |
| `BusinessDocument` | `src/venturescope/contracts/business.py` | Canonical shared business document contract |
| `BusinessSchema` | `schema/business.py` | Compatibility alias for `BusinessDocument` during migration |
| `BusinessSchemaExtractor` | `extraction/extractor.py` | Structured LLM extraction + deep-merge + validation |
| `SchemaDialogRouter` | `conversation/router_adapter.py` | Wraps `router/` into `ConversationRouter` protocol |
| `Settings` / `get_settings` | `config.py` | Single configuration source |

---

## Modules

### `app.py` — Streamlit UI

Entry point. Two cached resources built once per process: `get_checkpointer_pool()` and `get_manager(pool)`. UI state held in `st.session_state` as IDs/flags only, never full objects.

**Two-phase turn**: on submit, phase 1 sets `turn_in_flight=True` and re-renders with input disabled (so Playwright can observe it); phase 2 calls `manager.handle_user_message` then re-renders with input re-enabled.

Suggested answers come from `manager.active_suggested_answers()`, which reads `suggested_answers` from the LangGraph checkpointer state without invoking the graph.

---

### `conversation/` — orchestration layer

| File | Role |
|---|---|
| `manager.py` | `ConversationManager` — the only class the UI imports. Owns transaction choreography, idempotency, hard-failure recording. |
| `graph.py` | `build_graph()` composes the 5-node LangGraph: `route_if_needed → extract_if_applicable → decide_stop → compose_reply → advance`. `run_turn()` invokes it. |
| `state.py` | `ConversationState` Pydantic model (checkpointer payload). Also holds `FIELD_TO_PATH` / `PATH_TO_FIELD` mappings for schema dot-path navigation. |
| `intake.py` | Off-topic intake guard. `is_off_topic_message()` calls `llm.structured()` to classify a user message as out-of-scope; fails open on any error. `off_topic_redirect_reply()` builds the redirect message. `pending_open_router_question()` extracts a pending free-text router question from the session payload. |
| `router_adapter.py` | `SchemaDialogRouter` wraps `router/` into the `ConversationRouter` protocol. After router resolves, asks user to confirm the detected profile before proceeding. `_FakeRouterOpenAIClient` enables deterministic smoke tests. RESOLVED result with empty `selected_profiles` returns a soft redirect reply (logged as warning) instead of raising `RuntimeError`. |
| `checkpointer.py` | Builds `AsyncPostgresSaver` from the pool. |
| `checkpointer_setup.py` | One-time `CREATE TABLE IF NOT EXISTS` for LangGraph's `langgraph` schema — called by `make migrate`. |

**Graph node summary:**

- `route_if_needed` — if no profile yet, first runs the off-topic intake guard (`intake.is_off_topic_message()`); if off-topic, returns a redirect reply immediately without calling the router. Otherwise calls `router.advance()`. Returns a question turn (sets `assistant_reply` + `suggested_answers`) or a `RoutingResult` (sets `detected_profile` + `profile_questions`). If router resolves unresolved, sets `status=finalized`.
- `extract_if_applicable` — after profile is set and `current_question_index > 0`, first runs the off-topic intake guard against the pending question text; if off-topic, sets `assistant_reply` + `retry_current_question=True` and returns without extracting. Otherwise calls `extractor.extract()` focused on the previous question's field. On `ExtractionError` sets `retry_current_question=True`.
- `decide_stop` — finalizes when `is_profile_complete()` or all questions exhausted without retry.
- `compose_reply` — calls LLM to phrase the next question or the finalization summary. With `FakeLLMClient` returns a deterministic fallback string.
- `advance` — increments `current_question_index` (skipped on retry), promotes `new_schema` → `prior_schema`, clears per-turn fields.

---

### `llm/` — LLM abstraction

| File | Role |
|---|---|
| `client.py` | `LLMClient` Protocol: `complete()`, `structured()`, `complete_with_tools()`, `chat_completion()`. |
| `openai_client.py` | Real implementation using the `openai` SDK. |
| `fake_client.py` | `FakeLLMClient` — deterministic responses for tests and local fake mode (`VENTURESCOPE_FAKE_LLM=1`). |
| `factory.py` | `build_llm(settings)` — selects `FakeLLMClient` or `OpenAIClient`. |
| `langchain_adapter.py` | Wraps `LLMClient` into a LangChain `BaseChatModel` for graph nodes that use LangChain primitives. |
| `tools.py` | `ToolParam`, `ToolCall`, `ToolTurnResult` — shared data types for tool-calling turns. |
| `errors.py` | `LLMTimeoutError`, `LLMInvalidOutputError`. |

`LLMClient` is a structural Protocol — any class with matching methods satisfies it without inheriting. The router can receive an `openai.OpenAI` client directly (bypassing `LLMClient`); `router_adapter.py` wraps it behind `_FakeRouterOpenAIClient` in fake mode.

---

### `router/` — profile classification

Classifies a startup idea into a business profile via a stateful multi-turn LLM dialog. Used exclusively through `router_adapter.SchemaDialogRouter`.

**Two LLM roles:**
- **Agent** (`agent.py`) — decides next action by calling one of four tools.
- **Classifier** (`classifier.py`) — scores profiles via single-token `logprobs`; produces a probability distribution.

**Tools the agent can call:**
- `classify` — runs classifier; updates `session.last_distribution`. Blocked if monetization evidence is missing.
- `ask_user` / `ask_open` — pauses dialog and returns `RouterStep(status=QUESTION)` to caller.
- `submit_final_answer` — builds `RouterResult` from `session.last_distribution` (agent-provided profile names are ignored). Requires prior `classify` call and at least one question asked.
- `submit_unresolved_answer` — ends with `RouterResult(resolution != "resolved")`.

| File | Role |
|---|---|
| `dialog.py` | Main controller. `start_router_dialog()` initializes `RouterSession`. `continue_router_dialog()` runs the agent loop, executes tool calls, and returns `RouterStep`. `run_router_dialog()` is a convenience wrapper for automated callers. |
| `agent.py` | Single `run_agent_turn()` call: sends messages + tools to the LLM, normalizes tool calls. |
| `classifier.py` | `route_reasoning()` runs the classifier model with `logprobs`, smooths and normalizes into percent distribution. |
| `evidence.py` | `extract_revenue_evidence()` — structured LLM call that extracts `RevenueEvidence` (monetization known/unknown/none). Called as a gate before `classify` and `submit_final_answer`. |
| `profiles.py` | Loads JSON profiles, assigns short labels (`A`, `B`, `C`), builds prompt context. Skips `generic`. |
| `prompts.py` | `build_system_prompt()` for the agent. |
| `tools.py` | JSON schemas for the four agent tools. |
| `models.py` | `RouterSession`, `RouterStep`, `RouterResult`, `RouterQuestion`, `RoutingResult`, `RouterResolution`, etc. |
| `config.py` | `DEFAULT_MAX_QUESTIONS`, `DEFAULT_MAX_ITERATIONS`, model names, probability smoothing. |
| `evaluator.py` | Calibration harness: `EVAL_DATASET` (33 cases across 4 groups), `run_router_evaluation()`, `summarize_evaluation()`, `format_evaluation_summary()`. Uses scripted LLM answer provider. CLI entry: `venturescope-router-eval`. |
| `app.py` | Streamlit UI for manual router testing. CLI entry: `venturescope-router`. |

**`RouterResult.resolution`** is always set. `"resolved"` means `selected_profiles` is populated. Anything else (`"monetization_not_defined"`, `"out_of_taxonomy"`, `"insufficient_information"`) means unresolved — empty `selected_profiles` is not an error, always check `resolution` first.

---

### `extraction/` — schema extraction

Extracts structured financial parameters from free-form user text.

| File | Role |
|---|---|
| `extractor.py` | `BusinessSchemaExtractor.extract(request)` — calls `llm.structured()` with `_LLMExtractionResponse`, deep-merges with `prior_schema`, validates against `BusinessSchema`. Raises `ExtractionError` on any failure. |
| `merge.py` | `deep_merge(prior, partial)` — deterministic merge rules: dicts merge recursively; `Parameter`-shaped dicts (`{"value": ...}`) merge with non-null winning; lists of dicts merge index-wise; scalar lists replaced wholesale; `computed` key is never touched. |
| `prompts.py` | `PromptBuilder` — builds extraction and question-text prompts. |
| `models.py` | `ExtractionRequest`, `ExtractionResult`. |
| `errors.py` | `ExtractionError`. |

`ExtractionRequest` carries `idea_text`, `profile_name`, `focus_field` (name of the schema field being asked about), and `prior_schema`. The LLM returns `partial_schema` (sparse dict), which is then deep-merged.

---

### `contracts/` — business document contract

The shared contract layer for the gradually filled business document.
Read `src/venturescope/contracts/IMPLEMENTATION.md` and
`docs/adr/adr-0002-business-document-contracts.md` before changing
`BusinessSchema`, `Parameter`, computed metrics, profile field policy, schema
patching, or snapshot semantics.

Current direction:
- `BusinessDocument` is the canonical Pydantic object.
- `BusinessSchema` remains as a temporary compatibility alias.
- `contracts/` must stay dependency-light: standard library + Pydantic only.
- Conversation runtime state stays in LangGraph/conversation state, not in the
  business document.
- Modules propose field patches; they do not mutate the document directly.
- `Parameter[T]` is the canonical business claim wrapper: `value` is the
  calculator-facing aggregate, with provenance, confidence, source, status,
  dates, unit, currency, and notes.
- Aggregate parameters may use one-level decomposition:
  `Parameter.components: list[ParameterComponent]`. Components use
  `AtomicParameter`, not `Parameter`, so recursive component trees are not
  allowed.
- `Parameter.components_aggregation_valid` records whether the aggregate
  `value` has been checked against current `components` and `aggregation`;
  patching resets it to `None` when components or aggregation change.
- Patch paths target whole parameters or document-level fields, not parameter
  subfields such as `.value`, `.confidence`, or component internals.

### `schema/` — compatibility exports and profile JSON

Temporary compatibility layer for legacy imports. Real Pydantic model
definitions live in `contracts/`; `schema/` re-exports them while internal
imports migrate. Profile JSON files still live in `schema/profiles/`.

| File | Role |
|---|---|
| `business.py` | Re-exports `BusinessDocument` and `BusinessSchema` alias. |
| `core.py`, `revenue.py`, `customer_dynamics.py`, `computed.py`, `base.py` | Re-export compatibility modules for contract models. |
| `profiles/` | Legacy JSON files, one per business profile. Each file has `name`, `display_name`, `critical_parameters` / `required_parameters`, `suggested_question_order` / `question_order`, and `terminology`. |

`ConversationState.FIELD_TO_PATH` maps question field names (e.g. `"price_per_unit"`) to `BusinessSchema` dot-paths (e.g. `"revenue_streams[0].price_per_unit"`).

---

### `db/` — persistence

SQLAlchemy 2.0, `public` schema only. Alembic manages this schema exclusively.

| File | Role |
|---|---|
| `models.py` | `Conversation`, `Message`, `SchemaSnapshot` ORM classes. `Message.client_message_id` has a partial unique index (non-null only). `Message.seq` is allocated with a `FOR UPDATE` lock on the parent `Conversation` row to prevent races. |
| `repositories.py` | `ConversationRepo`, `MessageRepo`, `SnapshotRepo` — static-method helpers, all session-scoped. `MessageRepo.next_seq()` locks the `conversations` row before computing `MAX(seq)+1`. |
| `engine.py` | `get_engine()`, `SessionLocal` factory. |

**DB tables:**
- `conversations(id, created_at, updated_at, status, title, detected_profile, detected_profile_confidence)`
- `messages(id, conversation_id, seq, role, content, created_at, client_message_id, turn_status, meta)`
- `schema_snapshots(id, conversation_id, message_id, created_at, business_schema JSONB)`

`detected_profile` is the only graph-derived field written to SQL — it's needed for the conversation list display. All other runtime state lives in the checkpointer.

---

### `src/examples/` — runnable LLM client examples

Standalone scripts demonstrating each LLM client variant (`anthropic.py`, `openai.py`, `langchain.py`, `fake.py`). Not part of the production app. Run with `poetry run python src/examples/llm/<file>.py`.

---

## CI/CD and deployment

**Pipeline** (`.gitlab-ci.yml`):

| Stage | Trigger | What it does |
| --- | --- | --- |
| `test` | MR + push to `main` | `ruff check`, `ruff format --check`, `mypy src` |
| `build` | Push to `main` | `docker build`, push image to registry |
| `deploy` | Manual (or auto flag) | SCP compose files + run `infra/deploy/deploy.sh` on production host |

**Docker** (`Dockerfile`):
- Base: `python:3.12-slim`
- Installs Poetry, then `poetry install --no-root` (deps layer), then `poetry install` (app layer)
- Runs as non-root `appuser` (uid 1000)
- Health check on port 8501
- `CMD`: `streamlit run src/venturescope/app.py --server.headless true`

**Infrastructure:**
- `infra/compose/docker-compose.dev.yml` — local Postgres on default port
- `infra/compose/docker-compose.prod.yml` — production placeholder
- Production URL: `https://venturecalculator.online`

**Migration on deploy:** `make migrate` must run after each deploy (`alembic upgrade head` + `checkpointer_setup.py`). Alembic manages only `public.*`; never point it at `langgraph.*`.

---

## Conventions

- Python 3.12, `from __future__ import annotations` in every module.
- Ruff rules: `E, F, I, UP, B`; line length 100. mypy: `ignore_missing_imports=true`.
- Env defaults in `Settings` (`config.py`); all variables documented in `.env.example`. Use `VENTURESCOPE_` prefix except `OPENAI_API_KEY`.
- `@st.cache_resource` for process-lifetime objects; `st.session_state` for per-session IDs/flags only.
- Logging: IDs, statuses, error class names only — never user content, prompts, or checkpoint payloads.
- All UI text, LLM prompts, and assistant replies must be English. Tests enforce this.

## Anti-patterns

- Do not reconstruct LangGraph state from SQL rows.
- Do not write graph-owned fields (`current_question_index`, `router_session`, etc.) to `public.*`.
- Do not let Alembic autogenerate or touch `langgraph.*` objects.
- Do not bypass `client_message_id` idempotency or turn-in-progress guards.
- Do not treat empty `RouterResult.selected_profiles` as an error — check `resolution` first.
- Do not manually edit `poetry.lock` — use `make lock`.

