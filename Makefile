.PHONY: install lint test smoke run lock

install:
	poetry install --with dev

lint:
	poetry run ruff check .
	poetry run ruff format --check .
	poetry run mypy src

test:
	poetry run pytest

smoke:
	poetry run pytest tests/smoke

run:
	poetry run streamlit run src/venturescope/app.py

lock:
	poetry lock
