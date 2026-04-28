# VentureScope

Minimal project template.

## Structure

```text
src/venturescope/
  app.py
  config.py
  schema.py
  adapters/

infra/
  nginx/
  compose/
  deploy/

notebooks/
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
