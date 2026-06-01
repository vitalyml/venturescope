from __future__ import annotations

import logging

from _pytest.logging import LogCaptureFixture
from solders.pubkey import Pubkey

from venturescope.paywall import USDC_DEVNET_MINT
from venturescope.paywall.client import (
    FakeSolanaClient,
    LoggingSolanaClient,
    TxRecord,
)


def test_fake_enqueue_and_retrieve() -> None:
    client = FakeSolanaClient()
    reference = "Ref11111111111111111111111111111111111111111"
    tx = TxRecord(
        signature="Sig11111111111111111111111111111111111111111",
        slot=123,
        instructions=[{"kind": "transfer"}],
        token_balance_changes=[{"mint": USDC_DEVNET_MINT, "amount": 10_000}],
        status="confirmed",
        accounts=[reference, "merchant"],
    )

    client.enqueue_tx(reference, tx)

    signatures = client.get_signatures_for_address(reference)

    assert signatures == [
        type(signatures[0])(
            signature=tx.signature,
            slot=123,
            confirmation_status="confirmed",
        )
    ]
    assert client.get_transaction(tx.signature) == tx


def test_get_transaction_returns_enqueued_or_none() -> None:
    client = FakeSolanaClient()
    tx = TxRecord(
        signature="Sig22222222222222222222222222222222222222222",
        slot=456,
        instructions=[],
        token_balance_changes=[],
        status="processed",
        accounts=[],
    )

    client.enqueue_tx("Ref22222222222222222222222222222222222222222", tx)

    assert client.get_transaction(tx.signature) == tx
    assert client.get_transaction("missing-signature") is None


def test_ata_derivation_vector() -> None:
    client = FakeSolanaClient()
    owner = "7EYnhQoR9YM3N7UoaKRoA44Uy8JeaZV3qyouov87awMs"

    ata = client.get_associated_token_account(owner, USDC_DEVNET_MINT)

    assert ata == "6Kd3Y1zFnh4ZA8sezGuURGJeHgqE31VsTuDuxkEBkuuD"
    assert ata == str(Pubkey.from_string(ata))


def test_logging_redaction(caplog: LogCaptureFixture) -> None:
    inner = FakeSolanaClient()
    reference = "Ref33333333333333333333333333333333333333333"
    signature = "Sig33333333333333333333333333333333333333333"
    tx = TxRecord(
        signature=signature,
        slot=789,
        instructions=[],
        token_balance_changes=[],
        status="confirmed",
        accounts=[reference],
    )
    inner.enqueue_tx(reference, tx)
    client = LoggingSolanaClient(inner)

    with caplog.at_level(logging.INFO):
        assert client.get_signatures_for_address(reference) != []
        assert client.get_transaction(signature) == tx

    messages = [record.getMessage() for record in caplog.records]
    assert any("method=get_signatures_for_address" in message for message in messages)
    assert any("reference=Ref33333" in message for message in messages)
    assert any("method=get_transaction" in message for message in messages)
    assert any("signature=Sig33333" in message for message in messages)
    assert all(reference not in message for message in messages)
    assert all(signature not in message for message in messages)
    assert all("duration_ms=" in message for message in messages)
