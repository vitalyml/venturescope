# PROJECT KNOWLEDGE BASE

**Generated:** 2026-05-05
**Commit:** 1481156
**Branch:** 4-stitching-modules

## OVERVIEW

VentureScope is a Poetry-managed Python 3.12 Streamlit app for explainable startup financial modeling. Core flow: chat UI → `ConversationManager` → agentic router → planner LangGraph subgraph → PostgreSQL `public` tables plus LangGraph `langgraph` checkpointer threads.

## STRUCTURE

```text
.
├── src/venturescope/app.py          # Streamlit runtime entry point
├── src/venturescope/config.py       # cached Settings from .env + env vars
├── src/venturescope/conversation/   # SQL/graph orchestration boundary
├── src/venturescope/contracts/      # canonical BusinessDocument + patch ownership
├── src/venturescope/calculators/    # deterministic financial calculators
├── src/venturescope/planner/        # nested planner subgraph; own AGENTS.md
├── src/venturescope/router/         # agent/classifier routing subsystem; own AGENTS.md
├── src/venturescope/db/             # SQLAlchemy public-schema models/repos
├── src/venturescope/extraction/     # merge/prompt utilities still used by tests and schema flows
├── src/venturescope/llm/            # fake/real LLM client abstraction + LangChain adapter
├── src/venturescope/schema/         # Pydantic BusinessSchema + profile JSON; own AGENTS.md
├── alembic/                         # public-schema migrations only
├── infra/compose/                   # dev/e2e/prod Postgres compose files
├── tests/                           # pytest; e2e ignored by default
└── docs/adr/, docs/c4/              # decision records and versioned architecture diagrams
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Run the app | `src/venturescope/app.py`, `Makefile` | `make run` starts Postgres first, then Streamlit. |
| Add config | `src/venturescope/config.py`, `.env.example` | Use `VENTURESCOPE_` prefix except `OPENAI_API_KEY`. |
| Change chat flow | `src/venturescope/conversation/graph.py` | Outer graph is intentionally linear: route -> planner -> persist. |
| Change turn persistence | `src/venturescope/conversation/manager.py`, `src/venturescope/db/repositories.py` | Manager choreographs sessions, idempotency, graph call, reply/snapshot persistence. |
| Change planner behavior | `src/venturescope/planner/agent.py`, `src/venturescope/planner/__init__.py` | Nested graph owns acquisition, calculator action loop, and user-question interrupts. |
| Add planner search | `src/venturescope/planner/search.py` | `GeminiBackedSearch` uses `LLMClient` grounding; `NoopSearch` fallback. |
| Change business document contract | `src/venturescope/contracts/IMPLEMENTATION.md`, `docs/adr/adr-0002-business-document-contracts.md` | Read these before changing `BusinessDocument`, `Parameter`, computed metrics, profile policy, or patching. |
| Change calculators | `src/venturescope/calculators/` | Deterministic calculators write `computed.*` through `SchemaActor.CALCULATOR`. |
| Change routing | `src/venturescope/router/dialog.py`, `classifier.py`, `tools.py` | Agent controls tool flow; classifier owns profile probabilities. |
| Run router calibration | `src/venturescope/router/evaluator.py`, `notebooks/router/` | `poetry run venturescope-router-eval` writes reproducible JSON summaries. |
| Change schema fields | `src/venturescope/contracts/`, `src/venturescope/schema/`, `schema/profiles/*.json` | Contracts are canonical; `schema/` keeps compatibility exports and profile JSON. |
| Change DB schema | `src/venturescope/db/models.py`, `alembic/` | Alembic manages `public` only; checkpointer setup is separate. |
| LLM behavior | `src/venturescope/llm/` | `GeminiClient` implements grounding; `FakeLLMClient` for tests; `LoggingLLMClient` for payloads. |
| Paywall / Solana | `src/venturescope/paywall/`, `scripts/bootstrap_merchant_ata.py` | Devnet-only USDC paywall via Solana Pay. Includes merchant ATA bootstrap script and `docs/adr/adr-0003-devnet-usdc-paywall.md`. |
| Browser smoke tests | `tests/e2e/` | Fixtures reset DB and run Streamlit on port `8799`; Chromium installed via `make browsers`. |

## CODE MAP

| Symbol | Type | Location | Role |
|---|---|---|---|
| `main` | function | `app.py` | Streamlit UI, sidebar history, prompt queueing, suggested answers. |
| `get_manager` | function | `app.py` | Cached construction of manager, router, graph, checkpointer. |
| `Settings` / `get_settings` | model/function | `config.py` | Single application configuration source; `.env` loaded lazily. |
| `ConversationManager` | class | `conversation/manager.py` | End-to-end turn orchestration and SQL/checkpointer bridge. |
| `build_graph` / `run_turn` | functions | `conversation/graph.py` | Outer LangGraph workflow and invocation wrapper. |
| `ConversationState` | model | `conversation/state.py` | Checkpointer-owned runtime state for conversation and planner bridge fields. |
| `build_planner_graph` / `initial_state` | functions | `planner/agent.py` | Nested planner graph and profile-backed bootstrap state. |
| `run_planner_step` | function | `planner/runner.py` | Outer-graph helper for planner interrupt/resume. |
| `GeminiBackedSearch` | class | `planner/search.py` | Gemini grounded search backend mediated by `LLMClient`. |
| `start_router_dialog` / `continue_router_dialog` | functions | `router/dialog.py` | Agentic router lifecycle over `RouterSession`. |
| `run_and_save_evaluation` | function | `router/evaluator.py` | Scripted router calibration and metric report. |
| `GeminiClient` | class | `llm/gemini_client.py` | Concrete grounded LLM implementation with key rotation and lazy imports. |
| `LoggingLLMClient` | class | `llm/logging_decorator.py` | Transparent decorator that logs payloads, usage, and duration for any `LLMClient`. |
| `Conversation`, `Message`, `SchemaSnapshot` | ORM classes | `db/models.py` | Product-facing `public` persistence. |
| `MessageRepo.next_seq` | method | `db/repositories.py` | Locks parent conversation row before sequence allocation. |
| `BusinessSchema` | alias | `schema/business.py` | Compatibility export for the canonical business document. |
| `BusinessDocument` | model | `contracts/business.py` | Shared business document; `BusinessSchema` remains compatibility alias during migration. |
| `BusinessSchemaExtractor` | class | `extraction/extractor.py` | Legacy structured extraction library; not called by production chat flow. |
| `PaywallService` | class | `paywall/service.py` | Facade for intent creation, verification, and UI-agnostic unlock logic. |
| `PaymentVerifier` | class | `paywall/verifier.py` | Stateless logic for verifying on-chain USDC transfers against an intent. |
| `SolanaClient` | Protocol | `paywall/client.py` | Provider-neutral interface for Solana RPC; implemented by `RpcSolanaClient`, `FakeSolanaClient`, and `LoggingSolanaClient`. |

## CONVENTIONS

- Python 3.12, `from __future__ import annotations`, Ruff line length 100.
- Lint gate: `ruff check .`, `ruff format --check .`, then `mypy src`.
- `pyproject.toml` selects Ruff `E`, `F`, `I`, `UP`, `B`; mypy ignores missing imports and excludes `src/examples/`.
- Use Poetry for Python execution: `poetry run ...`; direct `python` is not the project command style.
- Env defaults live in `Settings`; `.env.example` documents runtime variables.
- Streamlit resources use `@st.cache_resource`; UI transient state stays in `st.session_state` IDs/flags.
- Paywall log redaction: `LoggingSolanaClient` must only log pubkey/signature prefixes (first 8 chars) to avoid sensitive string leakage in JSONL logs.
- Tests use `test_*.py`; `pyproject.toml` ignores `tests/e2e` unless invoked directly.
- Full conversation/planner tests use real Postgres and LangGraph `PostgresSaver`; fake LLM mode uses `VENTURESCOPE_FAKE_LLM=1`.

## ANTI-PATTERNS (THIS PROJECT)

- Do not reconstruct LangGraph runtime state from SQL rows on submit.
- Do not persist graph-owned runtime fields in `public.conversations` or repository models.
- Do not let Alembic manage or autogenerate `langgraph.*` objects.
- Do not emit full prompts, responses, or checkpoint payloads in subsystems; only the authorized LoggingLLMClient layer may record detailed invocation data (including user messages). All other code logs IDs/status/error classes only.
- Do not bypass `client_message_id` idempotency or turn-in-progress checks.
- Do not bypass paywall via mainnet or testnet RPC URLs; the implementation is strictly locked to devnet.
- Do not call `google.genai` outside `src/venturescope/llm/gemini_client.py`.
- Do not add Russian/Cyrillic text to UI, prompts, assistant replies, or agent docs; tests enforce English-only output.
- Do not infer a revenue profile from product category alone; explicit monetization evidence is required.
- Do not manually edit `poetry.lock`; regenerate with `make lock`.
- Do not change `BusinessSchema`, `Parameter`, computed metrics, profile field policy, or schema patching without first reading `src/venturescope/contracts/IMPLEMENTATION.md`.
- Do not add AI attribution footers or co-author trailers in commit messages unless explicitly requested.

## COMMANDS

```bash
make install      # poetry install --with dev
make lint         # ruff check ., ruff format --check ., mypy src
make db-up        # dev Postgres via infra/compose/docker-compose.dev.yml
make migrate      # Alembic public upgrade + LangGraph checkpointer setup
make test         # pytest -q, excluding tests/e2e by config
make browsers     # install Chromium for Playwright
make e2e          # Playwright smoke tests against live app + Postgres
make run          # db-up, then streamlit run src/venturescope/app.py
poetry run venturescope-router       # manual router check UI
poetry run venturescope-router-eval  # router calibration dataset
```

## NOTES

- `README.md` is outdated versus the actual module layout; prefer this file plus `docs/conversation-manager-spec.md` and ADRs.
- `src/venturescope/contracts/IMPLEMENTATION.md` and `docs/adr/adr-0002-business-document-contracts.md` define the `BusinessDocument` contract migration.
- `.gitlab-ci.yml`, `Dockerfile`, and production compose are placeholders; dev compose is functional.
- `streamlit*.log` files may be tracked despite `*.log` ignore rules; avoid adding new log artifacts.
- Router `README.md` currently contains Russian prose; keep newly generated agent-facing guidance English-only.
