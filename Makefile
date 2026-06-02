.DEFAULT_GOAL := help

COMPOSE_FILE ?= infra/compose/docker-compose.dev.yml

.PHONY: help install lint run lock db-up db-down db-reset migrate browsers test e2e c4-render c4-clean paywall-bootstrap paywall-demo

help: ## Show this help screen
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*##"}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install project dependencies
	poetry install --with dev

lint: ## Run ruff check, format check, and mypy
	poetry run ruff check .
	poetry run ruff format --check .
	poetry run mypy src

lock: ## Regenerate poetry.lock
	poetry lock

db-up: ## Start Postgres container (dev)
	docker compose -f $(COMPOSE_FILE) up -d --wait

db-down: ## Stop Postgres container (dev)
	docker compose -f $(COMPOSE_FILE) down

db-reset: ## Wipe Postgres volume (dev) — does not restart
	docker compose -f $(COMPOSE_FILE) down -v

migrate: ## Run Alembic migrations and set up LangGraph checkpointer schema
	poetry run alembic upgrade head
	poetry run python -m venturescope.conversation.checkpointer_setup

browsers: ## Install Playwright chromium browser
	poetry run playwright install --with-deps chromium

test: ## Run test suite (quiet)
	poetry run pytest -q

e2e: ## Run Playwright E2E smoke suite against live Streamlit + Postgres
	poetry run pytest tests/e2e -q

c4-render: ## Render docs/c4 PlantUML diagrams to SVG and PNG
	mkdir -p docs/c4/rendered
	docker run --rm -u $$(id -u):$$(id -g) -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e JAVA_TOOL_OPTIONS="-Duser.home=/tmp -Djava.util.prefs.userRoot=/tmp/java-prefs" -v "$$(pwd)/docs/c4:/workspace" -w /workspace plantuml/plantuml:latest -tsvg -o rendered system-context.puml container.puml components.puml dynamic-turn.puml
	docker run --rm -u $$(id -u):$$(id -g) -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e JAVA_TOOL_OPTIONS="-Duser.home=/tmp -Djava.util.prefs.userRoot=/tmp/java-prefs" -v "$$(pwd)/docs/c4:/workspace" -w /workspace plantuml/plantuml:latest -tpng -o rendered system-context.puml container.puml components.puml dynamic-turn.puml

c4-clean: ## Remove generated docs/c4 rendered diagrams
	rm -rf docs/c4/rendered

run: db-up ## Start Streamlit app (starts Postgres first)
	poetry run streamlit run src/venturescope/app.py

paywall-bootstrap: ## Bootstrap the merchant ATA for the paywall
	poetry run python scripts/bootstrap_merchant_ata.py

paywall-demo: ## Live paywall demo against devnet (seeds conv, opens modal, scan with Phantom)
	poetry run python scripts/demo_paywall_live.py $(if $(CONV),--conv $(CONV))
