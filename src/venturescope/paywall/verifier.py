"""Pure transaction verifier for Solana USDC paywall payments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from venturescope.paywall.client import SolanaClient, TxRecord

Confirmation = Literal["confirmed", "finalized"]

_TOKEN_PROGRAM_IDS = {
    "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
    "spl-token",
    "spl_token",
    "token",
}
_TRANSFER_TYPES = {
    "transfer",
    "transferChecked",
    "transfer_checked",
    "spl_token_transfer",
}
_CONFIRMATION_RANK = {
    "processed": 0,
    "confirmed": 1,
    "finalized": 2,
}
_FAILED_STATUSES = {"failed", "failure", "error", "err"}


@dataclass(frozen=True, slots=True)
class VerificationResult:
    ok: bool
    signature: str | None
    rejection_reason: str | None


@dataclass(frozen=True, slots=True)
class _Transfer:
    mint: str | None
    destination: str | None
    amount_atomic: int | None


class PaymentVerifier:
    def __init__(
        self,
        client: SolanaClient,
        expected_merchant_pubkey: str,
        expected_usdc_mint: str,
        confirmation: Confirmation,
    ) -> None:
        self._client: SolanaClient = client
        self._expected_merchant_pubkey: str = expected_merchant_pubkey
        self._expected_usdc_mint: str = expected_usdc_mint
        self._confirmation: Confirmation = confirmation

    def verify(self, reference_pubkey: str, expected_amount_atomic: int) -> VerificationResult:
        signatures = self._client.get_signatures_for_address(reference_pubkey)
        if signatures == []:
            return _reject("no_tx_found")

        expected_destination = self._client.get_associated_token_account(
            self._expected_merchant_pubkey,
            self._expected_usdc_mint,
        )
        rejection_reason = "no_valid_tx"

        for signature_info in signatures:
            tx = self._client.get_transaction(signature_info.signature)
            if tx is None or not _is_successful_tx(tx):
                continue

            if not _meets_confirmation(signature_info.confirmation_status, self._confirmation):
                rejection_reason = "confirmation_threshold"
                continue

            transfers = _token_transfers(tx.instructions)
            usdc_transfers = [
                transfer for transfer in transfers if transfer.mint == self._expected_usdc_mint
            ]
            if usdc_transfers == []:
                rejection_reason = "wrong_mint"
                continue

            candidate_reason = "no_valid_tx"
            for transfer in usdc_transfers:
                if transfer.destination != expected_destination:
                    candidate_reason = "wrong_destination"
                    continue
                if transfer.amount_atomic != expected_amount_atomic:
                    candidate_reason = "amount_mismatch"
                    continue
                if reference_pubkey not in tx.accounts:
                    candidate_reason = "reference_missing"
                    continue
                return VerificationResult(
                    ok=True,
                    signature=signature_info.signature,
                    rejection_reason=None,
                )
            rejection_reason = candidate_reason

        return _reject(rejection_reason)


def _reject(reason: str) -> VerificationResult:
    return VerificationResult(ok=False, signature=None, rejection_reason=reason)


def _is_successful_tx(tx: TxRecord) -> bool:
    return tx.status.lower() not in _FAILED_STATUSES


def _meets_confirmation(actual: str, expected: Confirmation) -> bool:
    actual_rank = _CONFIRMATION_RANK.get(actual)
    expected_rank = _CONFIRMATION_RANK[expected]
    return actual_rank is not None and actual_rank >= expected_rank


def _token_transfers(instructions: list[dict[str, Any]]) -> list[_Transfer]:
    transfers: list[_Transfer] = []
    for instruction in instructions:
        info = _instruction_info(instruction)
        if not _looks_like_token_transfer(instruction, info):
            continue
        transfers.append(
            _Transfer(
                mint=_string_field(info, "mint", "token_mint"),
                destination=_string_field(info, "destination", "destination_ata", "to"),
                amount_atomic=_amount_field(info),
            )
        )
    return transfers


def _instruction_info(instruction: dict[str, Any]) -> dict[str, Any]:
    parsed = instruction.get("parsed")
    if isinstance(parsed, dict):
        parsed_info = parsed.get("info")
        if isinstance(parsed_info, dict):
            return parsed_info
    return instruction


def _looks_like_token_transfer(instruction: dict[str, Any], info: dict[str, Any]) -> bool:
    program = _string_field(instruction, "program", "program_id", "programId")
    transfer_type = _string_field(instruction, "type", "kind") or _string_field(
        info, "type", "kind"
    )

    program_matches = program is None or program in _TOKEN_PROGRAM_IDS
    type_matches = transfer_type is None or transfer_type in _TRANSFER_TYPES
    has_transfer_fields = (
        _string_field(info, "mint", "token_mint") is not None and _amount_field(info) is not None
    )
    return program_matches and type_matches and has_transfer_fields


def _string_field(values: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = values.get(key)
        if isinstance(value, str):
            return value
    return None


def _amount_field(values: dict[str, Any]) -> int | None:
    for key in ("amount_atomic", "amount"):
        value = values.get(key)
        amount = _parse_atomic_amount(value)
        if amount is not None:
            return amount
    token_amount = values.get("tokenAmount")
    if isinstance(token_amount, dict):
        amount = _parse_atomic_amount(token_amount.get("amount"))
        if amount is not None:
            return amount
    return None


def _parse_atomic_amount(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None
