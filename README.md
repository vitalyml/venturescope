# VentureScope

Minimal project template.

## Structure

```text
src/venturescope/
  app.py               # Streamlit UI entry point
  config.py            # Settings from env / .env
  conversation/        # LangGraph graph, manager, checkpointer
  db/                  # SQLAlchemy models, repos, engine
  extraction/          # Structured LLM extraction + deep-merge
  llm/                 # LLM client abstraction (OpenAI + fake)
  router/              # Profile classifier, dialog controller
  schema/              # BusinessSchema Pydantic models + profile JSON

src/examples/
  llm/                 # Runnable LLM client usage examples

tests/
  e2e/                 # Playwright smoke tests (live Streamlit + Postgres)

alembic/               # public-schema migrations
docs/
  adr/                 # Architecture decision records
infra/
  compose/             # Docker Compose files (dev + prod)
  deploy/              # Production deploy script
```

## Local Run

```bash
poetry install
poetry run streamlit run src/venturescope/app.py
```

Router check app:

```bash
poetry run venturescope-router
```

## Checks

```bash
poetry run pre-commit run --all-files
poetry run pytest
```

Pre-commit hooks run automatically on `git commit`. They cover basic file checks,
Ruff lint fixes, and Ruff formatting.


## Jupyter Notebooks

For Jupyter MCP Server:

```bash
PATH="/usr/local/opt/python@3.12/bin:$PATH" poetry run jupyter lab \
  --IdentityProvider.token=MY_TOKEN \
  --ServerApp.allow_origin='*' \
  --no-browser \
  --port=8888
```
