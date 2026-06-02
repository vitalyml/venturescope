"""Solana client seam for the paywall."""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

from solders.pubkey import Pubkey
from solders.token.associated import get_associated_token_address


@dataclass(frozen=True, slots=True)
class SignatureInfo:
    signature: str
    slot: int
    confirmation_status: str


@dataclass(frozen=True, slots=True)
class TxRecord:
    signature: str
    slot: int
    instructions: list[dict[str, Any]]
    token_balance_changes: list[dict[str, Any]]
    status: str
    accounts: list[str]


@runtime_checkable
class SolanaClient(Protocol):
    def get_signatures_for_address(
        self,
        reference_pubkey: str,
        limit: int = 25,
    ) -> list[SignatureInfo]: ...

    def get_transaction(self, signature: str) -> TxRecord | None: ...

    def get_associated_token_account(self, owner_pubkey: str, mint_pubkey: str) -> str: ...

    def account_exists(self, pubkey: str) -> bool: ...


class FakeSolanaClient(SolanaClient):
    def __init__(self) -> None:
        self._reference_signatures: dict[str, list[str]] = defaultdict(list)
        self._transactions: dict[str, TxRecord] = {}
        self._signature_status: dict[str, str] = {}
        self._accounts: set[str] = set()

    def enqueue_tx(self, reference_pubkey: str, tx_record: TxRecord) -> None:
        self._reference_signatures[reference_pubkey].append(tx_record.signature)
        self._transactions[tx_record.signature] = tx_record
        self._signature_status[tx_record.signature] = tx_record.status

    def simulate_confirmation(self, signature: str, status: str) -> None:
        if signature not in self._transactions:
            return
        tx_record = self._transactions[signature]
        self._transactions[signature] = replace(tx_record, status=status)
        self._signature_status[signature] = status

    def set_account_exists(self, pubkey: str, exists: bool = True) -> None:
        if exists:
            self._accounts.add(pubkey)
        else:
            self._accounts.discard(pubkey)

    def get_signatures_for_address(
        self,
        reference_pubkey: str,
        limit: int = 25,
    ) -> list[SignatureInfo]:
        signatures = self._reference_signatures.get(reference_pubkey, [])
        result: list[SignatureInfo] = []
        for signature in reversed(signatures):
            tx = self._transactions.get(signature)
            if tx is None:
                continue
            result.append(
                SignatureInfo(
                    signature=signature,
                    slot=tx.slot,
                    confirmation_status=self._signature_status.get(signature, tx.status),
                )
            )
            if len(result) >= limit:
                break
        return result

    def get_transaction(self, signature: str) -> TxRecord | None:
        return self._transactions.get(signature)

    def get_associated_token_account(self, owner_pubkey: str, mint_pubkey: str) -> str:
        owner = Pubkey.from_string(owner_pubkey)
        mint = Pubkey.from_string(mint_pubkey)
        return str(get_associated_token_address(owner, mint))

    def account_exists(self, pubkey: str) -> bool:
        return pubkey in self._accounts


class LoggingSolanaClient(SolanaClient):
    def __init__(self, inner: SolanaClient, logger: logging.Logger | None = None) -> None:
        self._inner = inner
        self._logger = logger or logging.getLogger(__name__)

    def get_signatures_for_address(
        self,
        reference_pubkey: str,
        limit: int = 25,
    ) -> list[SignatureInfo]:
        started = time.perf_counter()
        error_class = ""
        try:
            result = self._inner.get_signatures_for_address(reference_pubkey, limit=limit)
            return result
        except Exception as exc:
            error_class = type(exc).__name__
            raise
        finally:
            duration_ms = _duration_ms(started)
            status = "ok" if error_class == "" else "error"
            self._log(
                level=logging.INFO if error_class == "" else logging.ERROR,
                method="get_signatures_for_address",
                reference=reference_pubkey,
                status=status,
                duration_ms=duration_ms,
                error_class=error_class,
            )

    def get_transaction(self, signature: str) -> TxRecord | None:
        started = time.perf_counter()
        error_class = ""
        result: TxRecord | None = None
        try:
            result = self._inner.get_transaction(signature)
            return result
        except Exception as exc:
            error_class = type(exc).__name__
            raise
        finally:
            duration_ms = _duration_ms(started)
            status = "found" if result is not None else ("error" if error_class else "missing")
            self._log(
                level=logging.INFO if error_class == "" else logging.ERROR,
                method="get_transaction",
                signature=signature,
                status=status,
                duration_ms=duration_ms,
                error_class=error_class,
            )

    def get_associated_token_account(self, owner_pubkey: str, mint_pubkey: str) -> str:
        started = time.perf_counter()
        error_class = ""
        try:
            result = self._inner.get_associated_token_account(owner_pubkey, mint_pubkey)
            return result
        except Exception as exc:
            error_class = type(exc).__name__
            raise
        finally:
            self._log(
                level=logging.INFO if error_class == "" else logging.ERROR,
                method="get_associated_token_account",
                status="derived" if error_class == "" else "error",
                duration_ms=_duration_ms(started),
                error_class=error_class,
            )

    def account_exists(self, pubkey: str) -> bool:
        started = time.perf_counter()
        error_class = ""
        result = False
        try:
            result = self._inner.account_exists(pubkey)
            return result
        except Exception as exc:
            error_class = type(exc).__name__
            raise
        finally:
            self._log(
                level=logging.INFO if error_class == "" else logging.ERROR,
                method="account_exists",
                reference=pubkey,
                status="present" if result else ("error" if error_class else "absent"),
                duration_ms=_duration_ms(started),
                error_class=error_class,
            )

    def _log(
        self,
        *,
        level: int,
        method: str,
        status: str,
        duration_ms: int,
        error_class: str,
        reference: str = "",
        signature: str = "",
    ) -> None:
        fields = [
            f"method={method}",
        ]
        if reference:
            fields.append(f"reference={_prefix(reference)}")
        if signature:
            fields.append(f"signature={_prefix(signature)}")
        fields.append(f"status={status}")
        fields.append(f"duration_ms={duration_ms}")
        fields.append(f"error_class={error_class}")
        self._logger.log(level, "solana.invocation %s", " ".join(fields))


def _prefix(value: str, length: int = 8) -> str:
    return value[:length]


def _duration_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


class PaywallRpcError(RuntimeError):
    def __init__(self, method: str, cause: BaseException) -> None:
        super().__init__(f"paywall RPC '{method}' failed: {type(cause).__name__}")
        self.method = method
        self.__cause__ = cause


def map_signatures_payload(payload: list[dict[str, Any]] | None) -> list[SignatureInfo]:
    if not payload:
        return []
    result: list[SignatureInfo] = []
    for item in payload:
        signature = item.get("signature")
        slot = item.get("slot")
        if not isinstance(signature, str) or not isinstance(slot, int):
            continue
        confirmation = item.get("confirmationStatus") or item.get("confirmation_status")
        if not isinstance(confirmation, str) or confirmation == "":
            confirmation = "processed"
        result.append(
            SignatureInfo(
                signature=signature,
                slot=slot,
                confirmation_status=confirmation,
            )
        )
    return result


def map_transaction_payload(payload: dict[str, Any] | None) -> TxRecord | None:
    if not payload:
        return None
    transaction = payload.get("transaction") or {}
    message = transaction.get("message") or {}
    meta = payload.get("meta") or {}
    signatures = transaction.get("signatures") or []
    signature = signatures[0] if signatures else ""
    slot = payload.get("slot")
    if not isinstance(signature, str) or not isinstance(slot, int):
        return None

    instructions_raw = message.get("instructions") or []
    instructions: list[dict[str, Any]] = [
        instruction for instruction in instructions_raw if isinstance(instruction, dict)
    ]

    accounts: list[str] = []
    for account_key in message.get("accountKeys") or []:
        if isinstance(account_key, str):
            accounts.append(account_key)
        elif isinstance(account_key, dict):
            pubkey = account_key.get("pubkey")
            if isinstance(pubkey, str):
                accounts.append(pubkey)

    token_balance_changes: list[dict[str, Any]] = []
    for balance in meta.get("postTokenBalances") or []:
        if not isinstance(balance, dict):
            continue
        ui_amount = balance.get("uiTokenAmount") or {}
        amount = ui_amount.get("amount") if isinstance(ui_amount, dict) else None
        token_balance_changes.append(
            {
                "mint": balance.get("mint"),
                "owner": balance.get("owner"),
                "amount": amount,
            }
        )

    err = meta.get("err")
    status = "failed" if err is not None else "confirmed"

    return TxRecord(
        signature=signature,
        slot=slot,
        instructions=instructions,
        token_balance_changes=token_balance_changes,
        status=status,
        accounts=accounts,
    )


def map_account_exists_payload(payload: dict[str, Any] | None) -> bool:
    if not payload:
        return False
    return payload.get("value") is not None


class RpcSolanaClient(SolanaClient):
    def __init__(
        self,
        rpc_url: str,
        commitment: str = "confirmed",
        *,
        client: Any = None,
    ) -> None:
        self._rpc_url = rpc_url
        self._commitment = commitment
        if client is not None:
            self._client = client
        else:
            from solana.rpc.api import Client as RpcClient
            from solana.rpc.commitment import Commitment

            self._client = RpcClient(rpc_url, commitment=Commitment(commitment))

    def get_signatures_for_address(
        self,
        reference_pubkey: str,
        limit: int = 25,
    ) -> list[SignatureInfo]:
        try:
            pubkey = Pubkey.from_string(reference_pubkey)
            response = self._client.get_signatures_for_address(pubkey, limit=limit)
            payload = _response_result(response)
            if not isinstance(payload, list):
                return []
            return map_signatures_payload(payload)
        except PaywallRpcError:
            raise
        except Exception as exc:
            raise PaywallRpcError("get_signatures_for_address", exc) from exc

    def get_transaction(self, signature: str) -> TxRecord | None:
        try:
            from solders.signature import Signature

            sig = Signature.from_string(signature)
            response = self._client.get_transaction(
                sig,
                encoding="jsonParsed",
                max_supported_transaction_version=0,
            )
            payload = _response_result(response)
            if not isinstance(payload, dict):
                return None
            return map_transaction_payload(payload)
        except PaywallRpcError:
            raise
        except Exception as exc:
            raise PaywallRpcError("get_transaction", exc) from exc

    def get_associated_token_account(self, owner_pubkey: str, mint_pubkey: str) -> str:
        owner = Pubkey.from_string(owner_pubkey)
        mint = Pubkey.from_string(mint_pubkey)
        return str(get_associated_token_address(owner, mint))

    def account_exists(self, pubkey: str) -> bool:
        try:
            response = self._client.get_account_info(Pubkey.from_string(pubkey))
            payload = _response_result(response)
            if not isinstance(payload, dict):
                return payload is not None and getattr(response, "value", None) is not None
            return map_account_exists_payload(payload)
        except PaywallRpcError:
            raise
        except Exception as exc:
            raise PaywallRpcError("account_exists", exc) from exc


def _response_result(response: Any) -> Any:
    to_json = getattr(response, "to_json", None)
    if callable(to_json):
        raw = to_json()
        if isinstance(raw, str | bytes | bytearray):
            decoded = json.loads(raw)
            if isinstance(decoded, dict):
                return decoded.get("result")
    return getattr(response, "value", None)
