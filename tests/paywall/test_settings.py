"""Tests for Solana USDC paywall settings validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from venturescope.config import Settings, get_settings
from venturescope.paywall import USDC_DECIMALS, USDC_DEVNET_MINT


def _load_settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    keys = [
        "VENTURESCOPE_SOLANA_CLUSTER",
        "VENTURESCOPE_SOLANA_RPC_URL",
        "VENTURESCOPE_USDC_MINT",
        "VENTURESCOPE_MERCHANT_PUBKEY",
        "VENTURESCOPE_PAYWALL_PRICE_USDC",
        "VENTURESCOPE_PAYWALL_CONFIRMATION",
        "VENTURESCOPE_PAYWALL_POLLING_SECONDS",
        "VENTURESCOPE_PAYWALL_POLLING_TIMEOUT_SECONDS",
        "VENTURESCOPE_PAYWALL_INTENT_TTL_SECONDS",
    ]
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VENTURESCOPE_DATABASE_URL", "postgresql+psycopg://x/x")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    try:
        return get_settings()
    finally:
        get_settings.cache_clear()


def test_default_settings_load_successfully(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _load_settings(monkeypatch)
    assert settings.solana_cluster == "devnet"
    assert settings.solana_rpc_url == "https://api.devnet.solana.com"
    assert settings.usdc_mint == USDC_DEVNET_MINT
    assert settings.paywall_price_usdc == pytest.approx(0.01)
    assert settings.paywall_confirmation == "confirmed"
    assert settings.paywall_polling_seconds == pytest.approx(2.0)
    assert settings.paywall_polling_timeout_seconds == pytest.approx(150.0)
    assert settings.paywall_intent_ttl_seconds == 1800
    assert USDC_DECIMALS == 6


def test_devnet_defaults_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _load_settings(
        monkeypatch,
        VENTURESCOPE_SOLANA_CLUSTER="devnet",
        VENTURESCOPE_SOLANA_RPC_URL="https://api.devnet.solana.com",
        VENTURESCOPE_USDC_MINT=USDC_DEVNET_MINT,
        VENTURESCOPE_PAYWALL_PRICE_USDC="0.01",
        VENTURESCOPE_PAYWALL_CONFIRMATION="confirmed",
    )
    assert settings.solana_cluster == "devnet"
    assert settings.usdc_mint == USDC_DEVNET_MINT


@pytest.mark.parametrize("cluster", ["mainnet-beta", "testnet", "localnet"])
def test_rejects_non_devnet_cluster(monkeypatch: pytest.MonkeyPatch, cluster: str) -> None:
    with pytest.raises(ValidationError, match="Solana cluster must be devnet-only"):
        _ = _load_settings(monkeypatch, VENTURESCOPE_SOLANA_CLUSTER=cluster)


@pytest.mark.parametrize(
    "rpc_url",
    [
        "https://api.mainnet-beta.solana.com",
        "https://api.testnet.solana.com",
        "https://example.com",
    ],
)
def test_rejects_non_devnet_rpc_url(monkeypatch: pytest.MonkeyPatch, rpc_url: str) -> None:
    with pytest.raises(ValidationError, match="devnet-only RPC URL"):
        _ = _load_settings(monkeypatch, VENTURESCOPE_SOLANA_RPC_URL=rpc_url)


def test_rejects_wrong_usdc_mint(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="pinned devnet mint"):
        _ = _load_settings(
            monkeypatch,
            VENTURESCOPE_USDC_MINT="EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
        )


@pytest.mark.parametrize("price", ["0", "-1.0", "11.0"])
def test_rejects_invalid_paywall_price(monkeypatch: pytest.MonkeyPatch, price: str) -> None:
    with pytest.raises(ValidationError, match="paywall_price_usdc"):
        _ = _load_settings(monkeypatch, VENTURESCOPE_PAYWALL_PRICE_USDC=price)


def test_merchants_pubkey_accepts_valid_base58(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _load_settings(
        monkeypatch,
        VENTURESCOPE_MERCHANT_PUBKEY="11111111111111111111111111111111",
    )
    assert settings.merchant_pubkey == "11111111111111111111111111111111"


def test_merchants_pubkey_rejects_garbage(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="Invalid VENTURESCOPE_MERCHANT_PUBKEY"):
        _ = _load_settings(monkeypatch, VENTURESCOPE_MERCHANT_PUBKEY="not-a-pubkey")
