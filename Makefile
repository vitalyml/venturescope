.PHONY: install lint run lock

install:
	poetry install --with dev

lint:
	poetry run ruff check .
	poetry run ruff format --check .
	poetry run mypy src

run:
	poetry run streamlit run src/venturescope/app.py

lock:
	poetry lock
