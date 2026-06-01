from __future__ import annotations

from dataclasses import replace
from typing import Literal

from venturescope.paywall import USDC_DEVNET_MINT
from venturescope.paywall.client import FakeSolanaClient, TxRecord
from venturescope.paywall.verifier import PaymentVerifier


MERCHANT = "7EYnhQoR9YM3N7UoaKRoA44Uy8JeaZV3qyouov87awMs"
REFERENCE = "Ref11111111111111111111111111111111111111111"
SIGNATURE = "Sig11111111111111111111111111111111111111111"
EXPECTED_ATA = "6Kd3Y1zFnh4ZA8sezGuURGJeHgqE31VsTuDuxkEBkuuD"
WRONG_MINT = "So11111111111111111111111111111111111111112"
WRONG_ATA = "WrongMerchantAta111111111111111111111111111111"
AMOUNT = 10_000


def test_accepts_valid_tx() -> None:
    client = FakeSolanaClient()
    client.enqueue_tx(REFERENCE, _tx())
    verifier = _verifier(client)

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is True
    assert result.signature == SIGNATURE
    assert result.rejection_reason is None


def test_rejects_no_tx_found() -> None:
    verifier = _verifier(FakeSolanaClient())

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is False
    assert result.signature is None
    assert result.rejection_reason == "no_tx_found"


def test_rejects_amount_under() -> None:
    client = FakeSolanaClient()
    client.enqueue_tx(REFERENCE, _tx(amount=AMOUNT - 1))
    verifier = _verifier(client)

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is False
    assert result.rejection_reason == "amount_mismatch"


def test_rejects_amount_over() -> None:
    client = FakeSolanaClient()
    client.enqueue_tx(REFERENCE, _tx(amount=AMOUNT + 1))
    verifier = _verifier(client)

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is False
    assert result.rejection_reason == "amount_mismatch"


def test_rejects_wrong_mint() -> None:
    client = FakeSolanaClient()
    client.enqueue_tx(REFERENCE, _tx(mint=WRONG_MINT))
    verifier = _verifier(client)

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is False
    assert result.rejection_reason == "wrong_mint"


def test_rejects_wrong_destination_ata() -> None:
    client = FakeSolanaClient()
    client.enqueue_tx(REFERENCE, _tx(destination=WRONG_ATA))
    verifier = _verifier(client)

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is False
    assert result.rejection_reason == "wrong_destination"


def test_rejects_reference_missing() -> None:
    client = FakeSolanaClient()
    client.enqueue_tx(REFERENCE, replace(_tx(), accounts=["payer", EXPECTED_ATA]))
    verifier = _verifier(client)

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is False
    assert result.rejection_reason == "reference_missing"


def test_rejects_unconfirmed_when_confirmation_finalized() -> None:
    client = FakeSolanaClient()
    client.enqueue_tx(REFERENCE, _tx(status="confirmed"))
    verifier = _verifier(client, confirmation="finalized")

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is False
    assert result.rejection_reason == "confirmation_threshold"


def test_accepts_json_parsed_transfer_checked_shape() -> None:
    client = FakeSolanaClient()
    client.enqueue_tx(
        REFERENCE,
        TxRecord(
            signature=SIGNATURE,
            slot=123,
            instructions=[
                {
                    "program": "spl-token",
                    "programId": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
                    "parsed": {
                        "info": {
                            "destination": EXPECTED_ATA,
                            "mint": USDC_DEVNET_MINT,
                            "tokenAmount": {
                                "amount": str(AMOUNT),
                                "decimals": 6,
                                "uiAmount": 0.01,
                                "uiAmountString": "0.01",
                            },
                        },
                        "type": "transferChecked",
                    },
                }
            ],
            token_balance_changes=[],
            status="confirmed",
            accounts=["payer", REFERENCE, EXPECTED_ATA],
        ),
    )
    verifier = _verifier(client)

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is True
    assert result.signature == SIGNATURE
    assert result.rejection_reason is None


def test_idempotent_returns_same_signature_on_repeat_call() -> None:
    client = FakeSolanaClient()
    client.enqueue_tx(REFERENCE, _tx())
    verifier = _verifier(client)

    first = verifier.verify(REFERENCE, AMOUNT)
    second = verifier.verify(REFERENCE, AMOUNT)

    assert first.ok is True
    assert second.ok is True
    assert first.signature == SIGNATURE
    assert second.signature == SIGNATURE


def test_newest_valid_candidate_wins() -> None:
    client = FakeSolanaClient()
    older_valid = _tx(signature="SigOlder1111111111111111111111111111111111111", slot=1)
    newer_valid = _tx(signature="SigNewer1111111111111111111111111111111111111", slot=2)
    client.enqueue_tx(REFERENCE, older_valid)
    client.enqueue_tx(REFERENCE, newer_valid)
    verifier = _verifier(client)

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is True
    assert result.signature == newer_valid.signature


def test_older_valid_candidate_survives_newer_invalid_candidate() -> None:
    client = FakeSolanaClient()
    older_valid = _tx(signature="SigOlder2222222222222222222222222222222222222", slot=1)
    newer_wrong_amount = _tx(
        signature="SigNewer2222222222222222222222222222222222222",
        slot=2,
        amount=AMOUNT + 1,
    )
    client.enqueue_tx(REFERENCE, older_valid)
    client.enqueue_tx(REFERENCE, newer_wrong_amount)
    verifier = _verifier(client)

    result = verifier.verify(REFERENCE, AMOUNT)

    assert result.ok is True
    assert result.signature == older_valid.signature


def _verifier(
    client: FakeSolanaClient,
    confirmation: Literal["confirmed", "finalized"] = "confirmed",
) -> PaymentVerifier:
    return PaymentVerifier(
        client=client,
        expected_merchant_pubkey=MERCHANT,
        expected_usdc_mint=USDC_DEVNET_MINT,
        confirmation=confirmation,
    )


def _tx(
    *,
    signature: str = SIGNATURE,
    slot: int = 123,
    mint: str = USDC_DEVNET_MINT,
    destination: str = EXPECTED_ATA,
    amount: int = AMOUNT,
    status: str = "confirmed",
) -> TxRecord:
    return TxRecord(
        signature=signature,
        slot=slot,
        instructions=[
            {
                "program": "spl-token",
                "kind": "transfer_checked",
                "mint": mint,
                "destination": destination,
                "amount_atomic": amount,
            }
        ],
        token_balance_changes=[],
        status=status,
        accounts=["payer", REFERENCE, destination],
    )
