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