"""Paywall package: Solana USDC devnet paywall building blocks.

Constants are defined eagerly so ``venturescope.config`` can import
``USDC_DEVNET_MINT`` without dragging in the service-layer modules that
themselves import ``Settings``. Service/client/verifier symbols are
re-exported lazily via PEP 562 ``__getattr__`` so downstream code can
still write ``from venturescope.paywall import PaywallService`` without
provoking a config-time circular import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .constants import USDC_DECIMALS, USDC_DEVNET_MINT


if TYPE_CHECKING:
    from venturescope.paywall.client import (
        FakeSolanaClient,
        LoggingSolanaClient,
        RpcSolanaClient,
        SignatureInfo,
        SolanaClient,
        TxRecord,
    )
    from venturescope.paywall.intent import new_reference_pubkey
    from venturescope.paywall.service import PaywallService, SessionFactory
    from venturescope.paywall.verifier import PaymentVerifier, VerificationResult


_LAZY_EXPORTS = {
    "FakeSolanaClient": "venturescope.paywall.client",
    "LoggingSolanaClient": "venturescope.paywall.client",
    "RpcSolanaClient": "venturescope.paywall.client",
    "SignatureInfo": "venturescope.paywall.client",
    "SolanaClient": "venturescope.paywall.client",
    "TxRecord": "venturescope.paywall.client",
    "PaymentVerifier": "venturescope.paywall.verifier",
    "VerificationResult": "venturescope.paywall.verifier",
    "PaywallService": "venturescope.paywall.service",
    "SessionFactory": "venturescope.paywall.service",
    "new_reference_pubkey": "venturescope.paywall.intent",
}


def __getattr__(name: str) -> Any:
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module 'venturescope.paywall' has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "FakeSolanaClient",
    "LoggingSolanaClient",
    "PaymentVerifier",
    "PaywallService",
    "RpcSolanaClient",
    "SessionFactory",
    "SignatureInfo",
    "SolanaClient",
    "TxRecord",
    "USDC_DECIMALS",
    "USDC_DEVNET_MINT",
    "VerificationResult",
    "new_reference_pubkey",
]
