"""Application configuration."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, cast

from dotenv import load_dotenv
from pydantic import BaseModel, field_validator
from solders.pubkey import Pubkey

from venturescope.paywall import USDC_DEVNET_MINT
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
        _ = load_profile(profile_name)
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


def _validate_solana_rpc_url(url: str) -> str:
    rpc_url = url.strip()
    lowered = rpc_url.lower()
    if not rpc_url or "mainnet" in lowered or "testnet" in lowered or "localnet" in lowered:
        raise ValueError(
            f"Invalid VENTURESCOPE_SOLANA_RPC_URL value: {url!r}. Expected a devnet-only RPC URL."
        )
    if "devnet" not in lowered:
        raise ValueError(
            f"Invalid VENTURESCOPE_SOLANA_RPC_URL value: {url!r}. Expected a devnet-only RPC URL."
        )
    return rpc_url


def _validate_paywall_price(price: float) -> float:
    if price <= 0 or price > 10.0:
        raise ValueError(
            f"Invalid VENTURESCOPE_PAYWALL_PRICE_USDC value: {price!r}. "
            "Expected a value greater than 0 and at most 10.0."
        )
    return price


def _validate_solana_cluster(cluster: str) -> Literal["devnet"]:
    if cluster != "devnet":
        raise ValueError("Solana cluster must be devnet-only.")
    return "devnet"


def _validate_paywall_confirmation(value: str) -> Literal["confirmed", "finalized"]:
    confirmation = value.strip()
    if confirmation == "confirmed":
        return "confirmed"
    if confirmation == "finalized":
        return "finalized"
    if confirmation not in {"confirmed", "finalized"}:
        raise ValueError(
            "Invalid VENTURESCOPE_PAYWALL_CONFIRMATION value: "
            f"{value!r}. Expected 'confirmed' or 'finalized'."
        )
    return cast(Literal["confirmed", "finalized"], confirmation)


def _validate_merchant_pubkey(pubkey: str | None) -> str | None:
    if pubkey is None:
        return None
    candidate = pubkey.strip()
    if not candidate:
        return None
    try:
        _ = Pubkey.from_string(candidate)
    except Exception as exc:  # solders raises typed errors depending on invalid input
        raise ValueError(
            f"Invalid VENTURESCOPE_MERCHANT_PUBKEY value: {pubkey!r}. "
            "Expected a valid Solana pubkey."
        ) from exc
    return candidate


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
    solana_cluster: Literal["devnet"] = "devnet"
    solana_real: bool = False
    solana_rpc_url: str = "https://api.devnet.solana.com"
    usdc_mint: str = USDC_DEVNET_MINT
    merchant_pubkey: str | None = "8RHdv9fiuuam5Qzc2Tu96eLkskFBwk7FUYTn1SqseYgR"
    paywall_price_usdc: float = 0.01
    paywall_confirmation: Literal["confirmed", "finalized"] = "confirmed"
    paywall_polling_seconds: float = 2.0
    paywall_polling_timeout_seconds: float = 150.0
    paywall_intent_ttl_seconds: int = 1800
    calculator_projection_months: int = 24
    calculator_monte_carlo_runs: int = 500
    calculator_random_seed: int = 42

    @field_validator("solana_cluster", mode="before")
    @classmethod
    def _validate_solana_cluster_field(cls, value: str) -> Literal["devnet"]:
        return _validate_solana_cluster(value)

    @field_validator("solana_rpc_url")
    @classmethod
    def _validate_solana_rpc_url_field(cls, value: str) -> str:
        return _validate_solana_rpc_url(value)

    @field_validator("usdc_mint")
    @classmethod
    def _validate_usdc_mint(cls, value: str) -> str:
        if value != USDC_DEVNET_MINT:
            raise ValueError("USDC mint must use the pinned devnet mint.")
        return value

    @field_validator("merchant_pubkey", mode="before")
    @classmethod
    def _validate_merchant_pubkey(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("merchant_pubkey must be a string or null.")
        return _validate_merchant_pubkey(value)

    @field_validator("paywall_price_usdc")
    @classmethod
    def _validate_paywall_price_usdc(cls, value: float) -> float:
        return _validate_paywall_price(value)

    @field_validator("paywall_confirmation", mode="before")
    @classmethod
    def _validate_paywall_confirmation_field(cls, value: str) -> Literal["confirmed", "finalized"]:
        return _validate_paywall_confirmation(value)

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
        solana_cluster=cast(Literal["devnet"], os.getenv("VENTURESCOPE_SOLANA_CLUSTER", "devnet")),
        solana_real=_as_bool(os.getenv("VENTURESCOPE_SOLANA_REAL")),
        solana_rpc_url=os.getenv("VENTURESCOPE_SOLANA_RPC_URL", "https://api.devnet.solana.com"),
        usdc_mint=os.getenv("VENTURESCOPE_USDC_MINT", USDC_DEVNET_MINT),
        merchant_pubkey=os.getenv(
            "VENTURESCOPE_MERCHANT_PUBKEY", "8RHdv9fiuuam5Qzc2Tu96eLkskFBwk7FUYTn1SqseYgR"
        ),
        paywall_price_usdc=float(os.getenv("VENTURESCOPE_PAYWALL_PRICE_USDC", "0.01")),
        paywall_confirmation=_validate_paywall_confirmation(
            os.getenv("VENTURESCOPE_PAYWALL_CONFIRMATION", "confirmed")
        ),
        paywall_polling_seconds=float(os.getenv("VENTURESCOPE_PAYWALL_POLLING_SECONDS", "2.0")),
        paywall_polling_timeout_seconds=float(
            os.getenv("VENTURESCOPE_PAYWALL_POLLING_TIMEOUT_SECONDS", "150.0")
        ),
        paywall_intent_ttl_seconds=int(
            os.getenv("VENTURESCOPE_PAYWALL_INTENT_TTL_SECONDS", "1800")
        ),
        calculator_projection_months=int(
            os.getenv("VENTURESCOPE_CALCULATOR_PROJECTION_MONTHS", "24")
        ),
        calculator_monte_carlo_runs=int(
            os.getenv("VENTURESCOPE_CALCULATOR_MONTE_CARLO_RUNS", "500")
        ),
        calculator_random_seed=int(os.getenv("VENTURESCOPE_CALCULATOR_RANDOM_SEED", "42")),
    )
