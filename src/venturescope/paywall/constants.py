"""Leaf-level paywall constants.

Kept dependency-free so other paywall modules (``service``, ``solana_pay``)
can import these without creating a cycle through ``venturescope.paywall``.
``venturescope.paywall`` re-exports the same names for public API stability.
"""

from __future__ import annotations

USDC_DEVNET_MINT: str = "4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU"
USDC_DECIMALS: int = 6

__all__ = ["USDC_DECIMALS", "USDC_DEVNET_MINT"]
