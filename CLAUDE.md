# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## LLM structured output — Pydantic with Field descriptions

When calling `llm.structured(schema=...)`, always define the schema as a Pydantic model with `Field(description=...)` on every field. The description is injected into the JSON schema and directly guides the model — a missing or vague description degrades output quality.

```python
class MyResponse(BaseModel):
    value: float = Field(..., description="Monthly cost in the target currency")
    confidence: Literal["high", "medium", "low"] = Field(..., description="...")
```

Note: `dict[str, Any]` fields are rejected by OpenAI structured output — use `list[ItemModel]` instead.

## Eval methodology — overfitting is FORBIDDEN

When working on eval pipelines (`notebooks/metrics/`), fixes must address **general failure classes**, not specific eval cases.

FORBIDDEN:

- Adding a magic constant tuned to a specific case (e.g. "multiply by 1.25 for UK")
- Writing regex patterns that match exactly the units seen in failing cases
- Any logic whose sole effect is making a specific test case pass

REQUIRED: ask "what is the general mechanism that breaks here, and what is the general fix?"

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

### When MCP can't see the notebook (0 cells, or Jupyter shows "Bad request / File Load Error")

This is a Jupytext mtime conflict: `.ipynb` and `.py` got out of sync (one is newer than the other beyond Jupytext's 1-second margin), and jupyter-collaboration refuses to load the notebook into a YDoc room.

**Resolve by aligning `.py` with the `.ipynb`**, not the other way around. The `.ipynb` is what Jupyter is actively using (with executed outputs, kernel state visible to the user). Treat it as the live state to preserve:

```bash
poetry run jupytext --sync path/to/notebook.ipynb
```

Passing the `.ipynb` argument forces Jupytext to use it as the source and update `.py`. Do **not** sync in the reverse direction here — it risks rewriting `.ipynb` from a stale `.py` and overwriting cell outputs the user just produced.

### Preserve cell outputs

Cell outputs (executed results, plots, error tracebacks) are expensive to regenerate and often the whole point of running a notebook. Default to operations that keep them:

- **Adding/editing cells**: prefer Jupyter MCP tools (`insert_cell`, `edit_cell_source`, `overwrite_cell_source`) — they edit the live YDoc and outputs of untouched cells survive.
- **When editing the paired `.py` and syncing `.py → .ipynb`**: Jupytext only replaces cell sources, existing outputs in `.ipynb` are kept. Still, back up `.ipynb` to `/tmp` before a sync if the run was expensive, and verify outputs survived afterwards.
- **Never `Write` a `.ipynb` wholesale** — that nukes outputs unconditionally.
- **`jupytext --sync` direction matters**: if `.ipynb` is newer (user just ran cells), syncing `.py → .ipynb` would only update unchanged cells' sources and leave outputs alone; but if `.py` is newer and the user has unsaved live state, prefer to sync `.ipynb → .py` instead (see previous section).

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
       ├─ Chat tab
       │   └─ ConversationManager              ← single facade the chat UI calls
       │        ├─ LangGraph StateGraph        ← outer 3-node graph, checkpointer-backed
       │        │   ├─ route_if_needed
       │        │   │    └─ SchemaDialogRouter ← delegates to router/
       │        │   ├─ planner_step
       │        │   │    └─ Planner subgraph   ← planner/ (plan / search / calculate)
       │        │   │         ├─ search/       ← web-research subagent (search_field)
       │        │   │         ├─ calculators/  ← deterministic calculator engine
       │        │   │         └─ extraction/   ← prompts + deep-merge helpers
       │        │   └─ persist
       │        ├─ LLMClient                   ← shared, llm/
       │        ├─ SQLAlchemy repos            ← public schema (db/)
       │        └─ LangGraph PostgresSaver     ← langgraph schema (checkpointer)
       └─ Calculator tab
           └─ ui.render_calculator_panel()     ← standalone, calls calculators/ directly
```

The chat flow drives a `BusinessDocument` through router → planner → calculator and back to the user. The Calculator tab is a parallel UI that builds a `BusinessDocument` from edited scalar inputs and runs the same calculator without touching conversation state.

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
| Change planner agent / decision policy | `planner/agent.py` |
| Change planner acquisition (decision → user/search/calc) | `planner/acquisition.py` |
| Change planner prompts / decomposition | `planner/prompts.py`, `planner/decompose.py` |
| Change web-search subagent (loop, map-reduce, cache) | `search/` |
| Change calculator engine | `calculators/subscription_recurring.py`, `calculators/SIMPLE_SUBSCRIPTION_V1.md` |
| Change goal-seek (threshold search over the calculator) | `calculators/goal_seek.py` |
| Change Lever Advisor (Pro) — goal-seek-over-tornado advisor | `lever_advisor/`, `docs/lever-advisor/design.md` |
| Change finished-analysis grounding context builder | `conversation/freeform_context.py` |
| Change extraction prompts / merge helpers | `extraction/` (prompts + deep-merge; main extraction loop lives in planner) |
| Change schema fields | `contracts/` first; `schema/` is a compatibility re-export layer |
| Change profile JSON | `schema/profiles/` |
| Change routing / classifier | `router/` |
| Change LLM behaviour | `llm/` |
| Change calculator UI panel (inputs / charts) | `ui/` |
| Change checkpointer serializer allowlist | `checkpoint_serde.py` |
| Change logging | `observability/logging.py` |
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
| `BusinessSchemaExtractor` | `extraction/extractor.py` | Legacy structured-extraction wrapper (deep-merge + validate). The chat flow now extracts via the planner; this class survives for tests and ad-hoc reuse. |
| `SchemaDialogRouter` | `conversation/router_adapter.py` | Wraps `router/` into `ConversationRouter` protocol |
| `run_planner_step` / `build_planner_graph` | `planner/__init__.py`, `planner/agent.py` | Outer-turn entry to the planner subgraph; returns `PlannerStepResult`. |
| `BusinessIdea` / `PlannerDecision` / `FieldEvidence` | `planner/schema.py` | Planner state, decision, and evidence records. |
| `search_field` | `search/public.py` | Sole public entry to the web-research subagent — resolves one `target_field` to `(FieldEvidence \| None, SearchTelemetry)`. |
| `SearchBudget` / `SearchTelemetry` | `search/schema.py` | Per-call search budget override and always-returned diagnostics. |
| `Formula` / `FormulaComponent` | `contracts/parameters.py` | Level-2 derivation stored on the `formula` field of `AtomicParameter` — arithmetic expression plus grounded components (ADR-0006). |
| `calculate_subscription_recurring` | `calculators/subscription_recurring.py` | Deterministic Simple Subscription V1 calculator: monthly rows, summary KPIs, tornado, Monte Carlo. |
| `render_calculator_panel` | `ui/panel.py` | Renders the Streamlit Calculator tab (inputs, KPIs, charts) |
| `MSGPACK_ALLOWLIST` | `checkpoint_serde.py` | Single source of truth for LangGraph msgpack-serializable types across both checkpointers. |
| `configure_logging` / `get_logger` | `observability/logging.py` | Loguru-based JSON logging facade. |
| `Settings` / `get_settings` | `config.py` | Single configuration source |

---

## Modules

### `app.py` — Streamlit UI

Entry point. Two cached resources built once per process: `get_checkpointer_pool()` and `get_manager(pool)`. UI state held in `st.session_state` as IDs/flags only, never full objects.

The main area renders two tabs: **Chat** (the conversation flow described below) and **Calculator** (the standalone subscription/recurring calculator panel from `ui/`, see the `ui/` module section).

**Two-phase turn**: on submit, phase 1 sets `turn_in_flight=True` and re-renders with input disabled (so Playwright can observe it); phase 2 calls `manager.handle_user_message` then re-renders with input re-enabled.

Suggested answers come from `manager.active_suggested_answers()`, which reads `suggested_answers` from the LangGraph checkpointer state without invoking the graph.

---

### `ui/` — interactive calculator panel

Streamlit components that wrap the Simple Subscription V1 calculator into a FitTrack-style panel. Rendered as the Calculator tab in `app.py` via `render_calculator_panel()`. Independent of the chat / `ConversationManager` flow — does not read or write conversation state.

| File | Role |
|---|---|
| `panel.py` | `render_calculator_panel()` — composes runtime controls (projection horizon, Monte Carlo runs, random seed), input editors, summary KPIs, and chart tabs. Single entry point exported from the package. |
| `calculator.py` | Editable scalar input specs that build a `BusinessDocument`, then run the subscription/recurring calculator. |
| `charts.py` | Altair charts driven by the calculator's result document: cash balance, MRR, subscribers, net cash flow, two tornado views, Monte Carlo ranges, raw data. |

---

### `conversation/` — outer-graph orchestration

| File | Role |
|---|---|
| `manager.py` | `ConversationManager` — the only class the UI imports. Owns transaction choreography, idempotency, hard-failure recording. |
| `graph.py` | `build_graph()` composes the outer 3-node LangGraph: `route_if_needed → planner_step → persist`. `run_turn()` invokes it. The heavy lifting lives in the planner subgraph (see `planner/`). |
| `state.py` | `ConversationState` Pydantic model (checkpointer payload). Also holds `FIELD_TO_PATH` / `PATH_TO_FIELD` mappings for schema dot-path navigation. |
| `intake.py` | Off-topic intake guard. `is_off_topic_message()` calls `llm.structured()` to classify a user message as out-of-scope; fails open on any error. `off_topic_redirect_reply()` builds the redirect message. `pending_open_router_question()` extracts a pending free-text router question from the session payload. |
| `router_adapter.py` | `SchemaDialogRouter` wraps `router/` into the `ConversationRouter` protocol. After router resolves, asks user to confirm the detected profile before proceeding. `_FakeRouterOpenAIClient` enables deterministic smoke tests. RESOLVED result with empty `selected_profiles` returns a soft redirect reply (logged as warning) instead of raising `RuntimeError`. |
| `checkpointer.py` | Builds `AsyncPostgresSaver` from the pool. |
| `checkpointer_setup.py` | One-time `CREATE TABLE IF NOT EXISTS` for LangGraph's `langgraph` schema — called by `make migrate`. |

**Outer-graph node summary:**

- `route_if_needed` — if no profile yet, first runs the off-topic intake guard (`intake.is_off_topic_message()`); if off-topic, returns a redirect reply immediately without calling the router. Otherwise calls `router.advance()`. Returns a question turn (sets `assistant_reply` + `suggested_answers`) or a `RoutingResult` (sets `detected_profile` + `profile_questions`). If router resolves unresolved, sets `status=finalized`.
- `planner_step` — once a profile is set, calls `run_planner_step(...)`. The planner subgraph runs its own plan / search / calculate loop and returns a `PlannerStepResult` with the new schema, optional question text, suggested answers, target field, and finalisation flag. On `result.soft_extraction_retry` the outer graph keeps `current_question_index` pinned and re-asks the same field.
- `persist` — finalises the turn: writes the chosen reply, updates `prior_schema` from the planner's `new_schema`, advances or pins the question index, and clears per-turn scratch fields. Schema snapshots written to SQL come from this node's payload.

See `docs/adr/0002-planner-subgraph.md` for the rationale behind the subgraph split.

---

### `planner/` — iterative extraction & calculator subgraph

Owns the inner LangGraph subgraph that drives evidence search, structured proposal of field values, deterministic calculator runs, and decisions about when to ask the user vs. continue internally. Operates on its own state, namespaced as `{conversation_id}:planner` in the checkpointer (see `docs/adr/0002-planner-subgraph.md`). Contributor notes live in `planner/AGENTS.md` and `planner/README.md`.

| File | Role |
|---|---|
| `__init__.py` | Public surface: `run_planner_step`, `planner_thread_id`, `PlannerStepResult`, plus re-exports of `BusinessIdea`, `PlannerDecision`, `FieldEvidence`, `Attempt`, `SearchResult`, `State`. |
| `agent.py` | Inner graph nodes — `plan_node` (LLM agent picking the next action), `search_node` (evidence retrieval), `calculate_node` (invokes `calculators/`). Hosts policy guards: capex sanity, currency mismatch detection, calculation-attempt limits, proactive component decomposition. |
| `schema.py` | Pydantic models for planner state: `PlannerState`, `State`, `Attempt`, `FieldEvidence`, `PlannerDecision`, `BusinessIdea`, `SearchHit`, `SearchResult`. |
| `schema_adapter.py` | Translates between the planner's evidence/decisions and `BusinessDocument` patches. |
| `prompts.py` | Agent prompts for plan/search/decompose turns. |
| `decompose.py` | Splits an aggregate field into one-level components when the user-supplied total is unexplained. Per ADR-0006 §D, the LLM may return an empty component list (decomposition is opt-out); the field then behaves as `direct` and is passed to the search subagent. |
| `acquisition.py` | Helpers that turn a planner decision into a question for the outer graph; also composes component payloads into `Parameter` patches once all sub-values are collected. |
| `config.py` | `PlannerSettings` / `get_planner_settings()` — model names, iteration limits, max ask-user attempts. |

Web search is delegated to the top-level `search/` package via `search_field(...)` — the planner does not own search backends or HTTP fetching anymore. See `search/` below and ADR-0005.

The planner's checkpointed state is co-serialized with the outer graph's state via `checkpoint_serde.MSGPACK_ALLOWLIST`; any new Pydantic type stored in planner state must be added there.

---

### `search/` — web-research subagent

Standalone subagent that resolves a single `target_field` to a `FieldEvidence` by orchestrating grounded web search, per-source extraction (map), and final reduction. Called from the planner's `search_node`; never imports from `venturescope.planner.*` (planner depends on search, not vice versa). See ADR-0005 (subsystem + per-parameter acquisition policy) and ADR-0006 (two-layer formula model: Level-1 component SUM × Level-2 arithmetic formula).

| File | Role |
|---|---|
| `public.py` | `search_field(*, target_field, idea, conversation_context, budget, on_event, ...)` — the only entry point the planner uses. Builds strong + weak LLM clients, ADK client, optional Postgres cache, then hands off to `agent.run_search_agent`. Returns `(FieldEvidence \| None, SearchTelemetry)`. |
| `agent.py` | LLM agent loop with three tools: `search_sub_metric` (delegates to `subsearch.execute_sub_search`), `compute` (safe arithmetic via `compute.evaluate_formula`), `finish` (returns final value + optional Level-2 `formula` + `variables`). Multiple `search_sub_metric` calls in one turn run in parallel. |
| `subsearch.py` | Map-reduce pipeline for one `search_sub_metric` call: cache lookup → grounded ADK call → HEAD-resolve redirect URLs → fetch top-K via lightpanda + trafilatura → per-source map (weak LLM) → FX convert → filter → synthesis gate → reduce (strong LLM) → cache write. Rejects off-tier fallback in reduce. |
| `compute.py` | `evaluate_formula(expression, variables)` — `simpleeval`-backed evaluator restricted to `+ - * / ()` and supplied numeric variables. No functions, no magic numbers in the expression. |
| `engine.py` | `GoogleAdkSearch` — sync adapter over `GeminiClient.grounded_web_search`. `ADK_SYNTHESIS_URL` constant filters synthesis-only "sources" from user-facing attribution (ADR-0005 §A). |
| `cache.py` | Postgres-backed cache for `search_sub_metric`. Key = `sha256(query\|measurement_spec\|location\|currency)`; `conversation_context` is intentionally excluded so two conversations reuse cached lookups. A row with `evidence_json IS NULL` is a negative cache entry. |
| `lightpanda.py` | Subprocess wrapper around the `lightpanda` headless-browser binary used for page rendering during fetch. |
| `events.py` | `ResearchEvent` Pydantic payload + `emit()` helper — structured progress events forwarded to the planner's `on_event` callback for UI cards. |
| `schema.py` | Public data types: `SearchBudget` (per-call override of `SearchSettings`) and `SearchTelemetry` (always returned, even on technical failure). |
| `config.py` | `SearchSettings` / `get_search_settings()` — agent + weak + ADK model names, tool-call ceiling, parallelism, top-K, cache TTL, transient-retry knobs. All overridable via `VENTURESCOPE_SEARCH_*` env vars. |

Failure modes (mirror `docs/search-integration/plan.md`):

- A: agent calls `finish` → `FieldEvidence` populated.
- B: `max_tool_calls` exhausted without `finish` → `(None, telemetry)`.
- C: upstream LLM/ADK error after transient retries → `(None, telemetry)`.
- D: agent finishes with `value=null` → `FieldEvidence(value=None, confidence="low")`.

---

### `calculators/` — deterministic financial engine

Pure-Python deterministic calculator for the subscription/recurring profile. Called both from the planner's `calculate_node` and the standalone `ui/` panel.

| File | Role |
|---|---|
| `subscription_recurring.py` | `calculate_subscription_recurring(document, *, projection_months, monte_carlo_runs, random_seed)` — returns a new `BusinessDocument` with `computed.subscription_recurring` populated (monthly rows, summary KPIs, tornado, Monte Carlo). Validates required fields and aggregate-component constraints; on failure returns `status=BLOCKED` with explicit error list. |
| `SIMPLE_SUBSCRIPTION_V1.md` | Product/spec notes describing the V1 model boundary, the "honest but limited" rule, and which inputs are required vs. blocked vs. warned. |

Constraints worth knowing:

- Single revenue stream only (multi-stream input is blocked).
- `launch_horizon_months > 0` requires `units_per_month_initial == 0`.
- Aggregates on `capex_initial`, `opex_salaries_monthly`, `opex_marketing_monthly`, `opex_other_monthly`, `variable_cost_per_unit` must carry at least one explanatory `ParameterComponent`. The `ui/` panel wraps scalar inputs into a single-component aggregate to satisfy this.
- Never vary in tornado/Monte Carlo: `founding_capital`, `opex_marketing` (management choices). Ranges come from `Parameter.valid_range`, falling back to confidence-derived widths in `contracts/uncertainty.py`.

---

### `llm/` — LLM abstraction

| File | Role |
|---|---|
| `client.py` | `LLMClient` Protocol: `complete()`, `structured()`, `complete_with_tools()`. |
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

**Single LLM role:**

- **Agent** (`agent.py`) — decides next action by calling one of four tools. Scoring is part of the agent's own `classify` tool call (agent emits `profile_scores`); `classifier.py` only provides normalization/threshold helpers, not a separate LLM call. See `docs/adr/0004-drop-classifier-logprobs.md`.

**Tools the agent can call:**

- `classify` — agent supplies `profile_scores` (one score per profile); dialog normalizes them into a percent distribution and stores it in `session.last_distribution`. Blocked if monetization evidence is missing.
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

### `extraction/` — extraction prompts and merge helpers

Originally the chat flow's structured-extraction layer. Most of that logic now lives in the planner subgraph; `extraction/` survives as a shared prompts + merge utility module. `conversation/graph.py` still imports `PromptBuilder` for question rephrasing.

| File | Role |
|---|---|
| `extractor.py` | `BusinessSchemaExtractor.extract(request)` — calls `llm.structured()` with `_LLMExtractionResponse`, deep-merges with `prior_schema`, validates against `BusinessSchema`. Raises `ExtractionError` on any failure. Used by tests and as a fallback path. |
| `merge.py` | `deep_merge(prior, partial)` — deterministic merge rules: dicts merge recursively; `Parameter`-shaped dicts (`{"value": ...}`) merge with non-null winning; lists of dicts merge index-wise; scalar lists replaced wholesale; `computed` key is never touched. |
| `prompts.py` | `PromptBuilder` — builds extraction and question-text prompts. Imported by both the planner and the outer graph. |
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

- **Two-layer formula model (ADR-0006).** A single number on a parameter can be
  assembled in two orthogonal ways: **Level 1** — `Parameter.components +
  aggregation` (SUM of unit-consistent components, owned by the planner); **Level
  2** — `AtomicParameter.formula` of type `Formula | None` (free arithmetic
  `+ - * / ()` over grounded variables, owned by the search subagent's `compute`
  tool). Level 2 may appear inside a Level-1 component or directly on a
  parameter with no Level-1 decomposition. A `Parameter` validator forbids
  carrying both `formula` and `components` / `aggregation` simultaneously.

- **Provenance lists.** `AtomicParameter.source_refs: list[str]` (ADR-0005)
  holds the full list of supporting URLs (e.g. all grounding URLs from a web
  search). `source_ref` (singular) is kept as the primary URL — typically
  `source_refs[0]` — for back-compat with existing snapshots and UI.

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

### `observability/` — logging facade

`logging.py` is the single configuration owner for first-party logging. `configure_logging(settings)` wires a JSON console sink, an optional rotated JSON file sink, and a stdlib intercept handler. `get_logger(name)` returns a Loguru logger; downstream modules should import this rather than configure their own. Records carry IDs, statuses, and error class names only — never user content, prompts, or checkpoint payloads.

---

### `checkpoint_serde.py` — LangGraph msgpack allowlist

Single source of truth for the Pydantic / enum types that LangGraph's checkpoint serializer must recognise. Both `conversation/checkpointer.py` (Postgres-backed) and `planner/agent.py` (in-memory planner saver) load this allowlist. Any new Pydantic type stored in graph state must be appended here, otherwise LangGraph will warn (or, in strict mode, refuse to serialize) on every conversation.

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
