"""Application configuration."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    database_url: str
    openai_model: str = "gpt-4o-mini"
    openai_timeout_s: float = 30.0
    fake_llm: bool = False
    fake_router_client: bool = False
    app_log_level: str = "INFO"
    langgraph_schema: str = "langgraph"
    openai_api_key: str | None = None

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
        langgraph_schema=os.getenv("VENTURESCOPE_LANGGRAPH_SCHEMA", "langgraph"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
