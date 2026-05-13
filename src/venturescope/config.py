"""Application configuration."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from venturescope.schema.profiles import load_profile

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_ROUTER_FIXED_RE = re.compile(r"^fixed:(?P<profile>[a-z0-9_-]+)$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def _validate_router_spec(spec: str) -> str:
    if spec == "agentic":
        return spec
    m = _ROUTER_FIXED_RE.match(spec)
    if not m:
        raise ValueError(
            f"Invalid VENTURESCOPE_ROUTER value: {spec!r}. Expected 'agentic' or 'fixed:<profile>'."
        )
    profile_name = m.group("profile")
    try:
        load_profile(profile_name)
    except FileNotFoundError as exc:
        raise ValueError(f"Unknown router profile: {profile_name!r}") from exc
    return spec


def _validate_currency_code(currency: str) -> str:
    if not _CURRENCY_RE.match(currency):
        raise ValueError(
            "Invalid VENTURESCOPE_DEFAULT_CURRENCY value: "
            f"{currency!r}. Expected a 3-letter uppercase currency code."
        )
    return currency


class Settings(BaseModel):
    database_url: str
    openai_model: str = "gpt-4o-mini"
    openai_timeout_s: float = 30.0
    fake_llm: bool = False
    fake_router_client: bool = False
    app_log_level: str = "INFO"
    log_file_path: str = "logs/venturescope.jsonl"
    log_file_retention: str = "14 days"
    log_file_enabled: bool = True
    # 0 means unlimited; positive values cap logged payload size.
    llm_log_max_payload_chars: int = 50_000
    langgraph_schema: str = "langgraph"
    openai_api_key: str | None = None
    router_spec: str = "agentic"
    default_location: str = "Unknown"
    default_currency: str = "USD"
    default_language: str = "en"
    calculator_projection_months: int = 24
    calculator_monte_carlo_runs: int = 500
    calculator_random_seed: int = 42

    def require_openai_api_key(self) -> str:
        if self.fake_llm:
            return self.openai_api_key or ""

        if self.openai_api_key is None:
            raise RuntimeError("OPENAI_API_KEY is required when fake_llm is disabled.")

        return self.openai_api_key


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "on"}


@lru_cache
def get_settings() -> Settings:
    _ = load_dotenv(PROJECT_ROOT / ".env")
    router_spec = _validate_router_spec(os.getenv("VENTURESCOPE_ROUTER", "agentic"))
    return Settings(
        database_url=os.getenv(
            "VENTURESCOPE_DATABASE_URL",
            "postgresql+psycopg://venture:venture@localhost:5432/venturescope",
        ),
        openai_model=os.getenv("VENTURESCOPE_OPENAI_MODEL", "gpt-4o-mini"),
        openai_timeout_s=float(os.getenv("VENTURESCOPE_OPENAI_TIMEOUT_S", "30.0")),
        fake_llm=_as_bool(os.getenv("VENTURESCOPE_FAKE_LLM")),
        fake_router_client=_as_bool(os.getenv("VENTURESCOPE_FAKE_ROUTER_CLIENT")),
        app_log_level=os.getenv("VENTURESCOPE_LOG_LEVEL", "INFO"),
        log_file_path=os.getenv("VENTURESCOPE_LOG_FILE_PATH", "logs/venturescope.jsonl"),
        log_file_retention=os.getenv("VENTURESCOPE_LOG_FILE_RETENTION", "14 days"),
        log_file_enabled=_as_bool(os.getenv("VENTURESCOPE_LOG_FILE_ENABLED"), default=True),
        # 0 means unlimited; positive values cap logged payload size.
        llm_log_max_payload_chars=int(os.getenv("VENTURESCOPE_LLM_LOG_MAX_PAYLOAD_CHARS", "50000")),
        langgraph_schema=os.getenv("VENTURESCOPE_LANGGRAPH_SCHEMA", "langgraph"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        router_spec=router_spec,
        default_location=os.getenv("VENTURESCOPE_DEFAULT_LOCATION", "Unknown"),
        default_currency=_validate_currency_code(os.getenv("VENTURESCOPE_DEFAULT_CURRENCY", "USD")),
        default_language=os.getenv("VENTURESCOPE_DEFAULT_LANGUAGE", "en"),
        calculator_projection_months=int(
            os.getenv("VENTURESCOPE_CALCULATOR_PROJECTION_MONTHS", "24")
        ),
        calculator_monte_carlo_runs=int(
            os.getenv("VENTURESCOPE_CALCULATOR_MONTE_CARLO_RUNS", "500")
        ),
        calculator_random_seed=int(os.getenv("VENTURESCOPE_CALCULATOR_RANDOM_SEED", "42")),
    )
