#!/usr/bin/env bash

set -euo pipefail

COMPOSE_FILE="/home/deploy/docker-compose.prod.yml"

echo "==> Logging in to GitLab registry..."
echo "$CI_REGISTRY_PASSWORD" | docker login -u "$CI_REGISTRY_USER" --password-stdin "$CI_REGISTRY"

echo "==> Pulling image: ${IMAGE}..."
docker compose -f "$COMPOSE_FILE" pull app

echo "==> Starting postgres if needed..."
docker compose -f "$COMPOSE_FILE" up -d postgres

echo "==> Running migrations..."
docker compose -f "$COMPOSE_FILE" run --rm app \
  sh -c "alembic upgrade head && python -m venturescope.conversation.checkpointer_setup"

echo "==> Restarting app..."
docker compose -f "$COMPOSE_FILE" up -d --no-deps --force-recreate app

echo "==> Done."
docker compose -f "$COMPOSE_FILE" ps
