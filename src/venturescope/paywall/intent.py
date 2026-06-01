"""Ephemeral reference-pubkey generation for paywall intents.

The Solana Pay ``reference`` parameter identifies an on-chain payment intent
without carrying any signing authority. We generate a fresh ``Keypair`` per
intent, extract only the base58 pubkey string, and discard the keypair (and
the private seed it carries) by dropping all local references before
returning. Nothing about the seed/private key is ever returned, logged, or
persisted.
"""

from __future__ import annotations

from solders.keypair import Keypair


def new_reference_pubkey() -> str:
    """Return a fresh base58 Solana pubkey suitable for use as a Solana Pay reference.

    The backing ``Keypair`` (and therefore its private seed) is created
    transiently inside this function and is not returned. The pubkey alone
    has no spending authority; it is purely an on-chain marker the verifier
    uses to locate the satisfying transaction.
    """

    keypair = Keypair()
    pubkey = str(keypair.pubkey())
    # Explicitly drop the keypair so the seed material does not outlive this
    # function frame any longer than necessary.
    del keypair
    return pubkey


__all__ = ["new_reference_pubkey"]
