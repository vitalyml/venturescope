"""Solana Pay URI helpers for the paywall."""

from __future__ import annotations

from decimal import ROUND_DOWN, Decimal
from urllib.parse import quote, urlencode

from .constants import USDC_DEVNET_MINT


def build_solana_pay_transfer_uri(
    recipient_pubkey: str,
    amount_usdc: Decimal,
    reference_pubkey: str,
    *,
    label: str,
    message: str,
    memo: str | None = None,
    spl_token: str = USDC_DEVNET_MINT,
) -> str:
    """Build a Solana Pay transfer URI."""

    params: list[tuple[str, str]] = [
        ("amount", _format_amount(amount_usdc)),
        ("spl-token", spl_token),
        ("reference", reference_pubkey),
        ("label", label),
        ("message", message),
    ]
    if memo is not None:
        params.append(("memo", memo))
    return f"solana:{recipient_pubkey}?{urlencode(params, quote_via=quote, safe='')}"


def _format_amount(amount: Decimal) -> str:
    if amount.is_nan() or amount.is_infinite():
        raise ValueError("amount_usdc must be finite")
    if amount <= 0:
        raise ValueError("amount_usdc must be positive")

    quantized = amount.quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
    if quantized != amount:
        raise ValueError("amount_usdc supports at most 6 decimal places")

    return format(quantized, "f").rstrip("0").rstrip(".")
