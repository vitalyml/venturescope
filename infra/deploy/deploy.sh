#!/usr/bin/env bash

set -euo pipefail

APP_DIR="/opt/venturescope"
COMPOSE_FILE="$APP_DIR/docker-compose.prod.yml"
ENV_FILE="$APP_DIR/.env"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8501/_stcore/health}"

cd "$APP_DIR"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing $ENV_FILE"
  exit 1
fi

if [[ -n "${CI_REGISTRY:-}" ]] && [[ -n "${CI_REGISTRY_USER:-}" ]] && [[ -n "${CI_REGISTRY_PASSWORD:-}" ]]; then
  echo "$CI_REGISTRY_PASSWORD" | docker login "$CI_REGISTRY" -u "$CI_REGISTRY_USER" --password-stdin
fi

docker compose -f "$COMPOSE_FILE" pull
docker compose -f "$COMPOSE_FILE" up -d

curl --fail --silent --show-error "$HEALTH_URL" >/dev/null
echo "Deployment completed successfully."
