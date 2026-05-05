# PROJECT KNOWLEDGE BASE

**Generated:** 2026-04-27
**Commit:** bd22fd3
**Branch:** 1-create-chat-and-conversation-manager-light

## OVERVIEW

VentureScope is a Poetry-managed Python 3.12 Streamlit app for explainable startup financial modeling. Core flow: chat UI → `ConversationManager` → LangGraph workflow → LLM/router/extraction → PostgreSQL `public` tables plus LangGraph `langgraph` checkpointer tables.

## STRUCTURE

```text
.
├── src/venturescope/app.py          # Streamlit runtime entry point
├── src/venturescope/config.py       # cached Settings from .env + env vars
├── src/venturescope/conversation/   # orchestration, graph, checkpointer setup
├── src/venturescope/contracts/      # shared BusinessDocument contract models/docs
├── src/venturescope/db/             # SQLAlchemy public-schema models/repos
├── src/venturescope/extraction/     # prompt + structured extraction + merge
├── src/venturescope/llm/            # fake/real LLM client abstraction
├── src/venturescope/router/         # stub/fixed profile router abstraction
├── src/venturescope/schema/         # Pydantic BusinessSchema + profile JSON
├── alembic/                         # public-schema migrations only
├── infra/compose/                   # dev Postgres compose file
├── tests/e2e/                       # Playwright + live Streamlit/Postgres
└── docs/adr/                        # state-ownership architecture decisions
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Run the app | `src/venturescope/app.py`, `Makefile` | `make run` starts Postgres first, then Streamlit. |
| Add config | `src/venturescope/config.py`, `.env.example` | Use `VENTURESCOPE_` prefix except `OPENAI_API_KEY`. |
| Change chat flow | `src/venturescope/conversation/graph.py` | Linear graph: classify → extract → stop → reply → advance. |
| Change turn persistence | `src/venturescope/conversation/manager.py`, `src/venturescope/db/repositories.py` | Manager owns transaction choreography; repos are session-scoped helpers. |
| Change DB schema | `src/venturescope/db/models.py`, `alembic/` | Alembic manages `public` only. |
| Change extraction | `src/venturescope/extraction/` | Deep-merge sparse LLM output, then validate with `BusinessSchema`. |
| Change business document contract | `src/venturescope/contracts/IMPLEMENTATION.md`, `docs/adr/adr-0002-business-document-contracts.md` | Read these before changing `BusinessSchema`, `Parameter`, computed metrics, profile policy, or patching. |
| Change current schema fields | `src/venturescope/schema/` | Current implementation lives here until contracts migration; keep profile JSON paths and tests aligned. |
| Change routing | `src/venturescope/router/` | Current phase uses `stub` and `fixed:<profile>` only. |
| LLM behavior | `src/venturescope/llm/` | `FakeLLMClient` enables deterministic tests and local fake mode. |
| Browser smoke tests | `tests/e2e/` | Fixtures reset DB, migrate, run Streamlit on port `8799`. |

## CODE MAP

| Symbol | Type | Location | Role |
|---|---|---|---|
| `main` | function | `app.py` | Streamlit UI, sidebar history, submit/rerun handling. |
| `get_manager` | function | `app.py` | Cached construction of manager, graph, router, LLM, checkpointer. |
| `Settings` / `get_settings` | model/function | `config.py` | Single configuration source; `.env` loaded lazily. |
| `ConversationManager` | class | `conversation/manager.py` | End-to-end turn orchestration and persistence bridge. |
| `build_graph` / `run_turn` | functions | `conversation/graph.py` | LangGraph state machine and invocation wrapper. |
| `ConversationState` | model | `conversation/state.py` | Checkpointer-owned runtime state. |
| `Conversation`, `Message`, `SchemaSnapshot` | ORM classes | `db/models.py` | Product-facing `public` persistence. |
| `MessageRepo.next_seq` | method | `db/repositories.py` | Locks parent conversation row before sequence allocation. |
| `BusinessSchema` | model | `schema/business.py` | Canonical financial schema and completeness calculation. |
| `BusinessDocument` | model | `contracts/business.py` | Shared business document; `BusinessSchema` remains compatibility alias during migration. |
| `BusinessSchemaExtractor` | class | `extraction/extractor.py` | Structured LLM output, merge, validation. |

## CONVENTIONS

- Python 3.12, `from __future__ import annotations`, Ruff line length 100.
- Lint gate: `ruff check`, `ruff format --check`, then `mypy src`.
- `pyproject.toml` selects Ruff `E`, `F`, `I`, `UP`, `B`; mypy ignores missing imports.
- Use Poetry for Python execution: `poetry run ...`; direct `python` is not the project command style.
- Env defaults live in `Settings`; `.env.example` documents runtime variables.
- Streamlit resource construction uses `@st.cache_resource`; UI transient state uses `st.session_state` IDs/flags only.
- Tests use `test_*.py`; integration tests may require `make db-up && make migrate`.

## ANTI-PATTERNS (THIS PROJECT)

- Do not reconstruct LangGraph runtime state from SQL rows on submit.
- Do not persist graph-owned fields such as `current_question_index` in `public.conversations`.
- Do not let Alembic manage or autogenerate `langgraph.*` objects.
- Do not log raw user content, prompts, or checkpoint payloads; log IDs/status/error classes only.
- Do not bypass `client_message_id` idempotency or turn-in-progress checks.
- Do not add Russian/Cyrillic UI, prompts, or assistant replies; tests enforce English-only output.
- Do not manually edit `poetry.lock`; regenerate with `make lock`.
- Do not change `BusinessSchema`, `Parameter`, computed metrics, profile field policy, or schema patching without first reading `src/venturescope/contracts/IMPLEMENTATION.md`.

## COMMANDS

```bash
make install      # poetry install --with dev
make lint         # ruff check, ruff format --check, mypy src
make db-up        # dev Postgres via infra/compose/docker-compose.dev.yml
make migrate      # Alembic public upgrade + LangGraph checkpointer setup
make test         # pytest -q
make browsers     # install Chromium for Playwright
make e2e          # Playwright smoke tests against live app + Postgres
make run          # db-up, then streamlit run src/venturescope/app.py
```

## NOTES

- `README.md` is outdated versus the actual module layout; prefer this file plus `docs/conversation-manager-spec.md` for architecture.
- `src/venturescope/contracts/IMPLEMENTATION.md` and `docs/adr/adr-0002-business-document-contracts.md` define the `BusinessDocument` contract migration.
- `.gitlab-ci.yml`, `Dockerfile`, and production compose are placeholders.
- `streamlit.log` is tracked even though `*.log` is ignored; avoid adding new log artifacts.
- Full conversation tests use real Postgres and LangGraph `PostgresSaver`; fake mode is controlled with `VENTURESCOPE_FAKE_LLM=1`.
