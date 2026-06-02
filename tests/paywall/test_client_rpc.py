from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest
from solders.pubkey import Pubkey

from venturescope.paywall import USDC_DEVNET_MINT
from venturescope.paywall.client import (
    PaywallRpcError,
    RpcSolanaClient,
    SignatureInfo,
    TxRecord,
    map_account_exists_payload,
    map_signatures_payload,
    map_transaction_payload,
)


@dataclass
class FakeRpcResponse:
    payload: dict[str, Any]
    value: Any = None

    def to_json(self) -> str:
        return json.dumps(self.payload)


class _StubRpcClient:
    def __init__(self, responses: dict[str, Any]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def get_signatures_for_address(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("get_signatures_for_address", args, kwargs))
        return self._resolve("get_signatures_for_address")

    def get_transaction(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("get_transaction", args, kwargs))
        return self._resolve("get_transaction")

    def get_account_info(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("get_account_info", args, kwargs))
        return self._resolve("get_account_info")

    def _resolve(self, method: str) -> Any:
        outcome = self._responses[method]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


_SIG1 = "5j7s6NiJS3JAkvgkoc18WVAsiSaci2pxB2A6ueCJP4tprA2TFg9wSyTLeYouxPBJEMzJinENTkpA52YStRW5Dia7"
_SIG2 = "2c4xWzCsCgYrXhVc4SqGtSAjDoFs8XRYG6BvW6dXqHpC8YRdmEKqfnudp1g8YfMP9NWWahkvNqA4DBExKWfm9cTd"

SIGNATURE_PAYLOAD: list[dict[str, Any]] = [
    {
        "signature": _SIG1,
        "slot": 4242,
        "err": None,
        "memo": None,
        "blockTime": None,
        "confirmationStatus": "confirmed",
    },
    {
        "signature": _SIG2,
        "slot": 4200,
        "err": None,
        "memo": None,
        "blockTime": None,
        "confirmationStatus": "finalized",
    },
]


REFERENCE_PUBKEY = "7EYnhQoR9YM3N7UoaKRoA44Uy8JeaZV3qyouov87awMs"
MERCHANT_OWNER = "8mFFnzaBHrgWvuYZTGJZxV66qLZpKKxNZpwoxKy2ya9b"


TX_PAYLOAD: dict[str, Any] = {
    "slot": 4242,
    "blockTime": None,
    "transaction": {
        "message": {
            "accountKeys": [
                {
                    "pubkey": REFERENCE_PUBKEY,
                    "signer": False,
                    "writable": False,
                    "source": "transaction",
                },  # noqa: E501
                {
                    "pubkey": MERCHANT_OWNER,
                    "signer": True,
                    "writable": True,
                    "source": "transaction",
                },  # noqa: E501
            ],
            "instructions": [
                {
                    "program": "spl-token",
                    "programId": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
                    "parsed": {
                        "info": {
                            "amount": "10000",
                            "authority": MERCHANT_OWNER,
                            "destination": "6Kd3Y1zFnh4ZA8sezGuURGJeHgqE31VsTuDuxkEBkuuD",
                            "mint": USDC_DEVNET_MINT,
                            "source": "Source11111111111111111111111111111111111111",
                            "tokenAmount": {
                                "amount": "10000",
                                "decimals": 6,
                                "uiAmount": 0.01,
                                "uiAmountString": "0.01",
                            },
                        },
                        "type": "transferChecked",
                    },
                }
            ],
            "recentBlockhash": "11111111111111111111111111111111",
        },
        "signatures": [
            "5j7s6NiJS3JAkvgkoc18WVAsiSaci2pxB2A6ueCJP4tprA2TFg9wSyTLeYouxPBJEMzJinENTkpA52YStRW5Dia7"
        ],
    },
    "meta": {
        "err": None,
        "status": {"Ok": None},
        "fee": 5000,
        "preBalances": [1, 2],
        "postBalances": [1, 2],
        "postTokenBalances": [
            {
                "accountIndex": 0,
                "mint": USDC_DEVNET_MINT,
                "owner": MERCHANT_OWNER,
                "programId": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
                "uiTokenAmount": {
                    "amount": "10000",
                    "decimals": 6,
                    "uiAmount": 0.01,
                    "uiAmountString": "0.01",
                },
            }
        ],
    },
}


def _make_response(result: Any) -> FakeRpcResponse:
    return FakeRpcResponse(payload={"jsonrpc": "2.0", "id": 1, "result": result})


def test_maps_get_signatures_response() -> None:
    signatures = map_signatures_payload(SIGNATURE_PAYLOAD)

    assert signatures == [
        SignatureInfo(
            signature=SIGNATURE_PAYLOAD[0]["signature"],
            slot=4242,
            confirmation_status="confirmed",
        ),
        SignatureInfo(
            signature=SIGNATURE_PAYLOAD[1]["signature"],
            slot=4200,
            confirmation_status="finalized",
        ),
    ]


def test_maps_get_signatures_empty_and_missing_status() -> None:
    assert map_signatures_payload([]) == []
    assert map_signatures_payload(None) == []
    mapped = map_signatures_payload(
        [
            {
                "signature": "abc",
                "slot": 1,
                "confirmationStatus": None,
            }
        ]
    )
    assert mapped == [SignatureInfo(signature="abc", slot=1, confirmation_status="processed")]


def test_maps_get_transaction_response_to_txrecord() -> None:
    record = map_transaction_payload(TX_PAYLOAD)

    assert record is not None
    assert isinstance(record, TxRecord)
    assert record.signature == TX_PAYLOAD["transaction"]["signatures"][0]
    assert record.slot == 4242
    assert record.status == "confirmed"
    assert REFERENCE_PUBKEY in record.accounts
    assert MERCHANT_OWNER in record.accounts
    assert record.instructions == TX_PAYLOAD["transaction"]["message"]["instructions"]
    assert record.token_balance_changes == [
        {"mint": USDC_DEVNET_MINT, "owner": MERCHANT_OWNER, "amount": "10000"}
    ]


def test_maps_failed_transaction_to_failed_status() -> None:
    payload = json.loads(json.dumps(TX_PAYLOAD))
    payload["meta"]["err"] = {"InstructionError": [0, "Custom"]}

    record = map_transaction_payload(payload)

    assert record is not None
    assert record.status == "failed"


def test_maps_missing_transaction_payload_returns_none() -> None:
    assert map_transaction_payload(None) is None
    assert map_transaction_payload({}) is None


def test_maps_account_exists_payload() -> None:
    assert map_account_exists_payload({"context": {"slot": 1}, "value": {"lamports": 0}}) is True
    assert map_account_exists_payload({"context": {"slot": 1}, "value": None}) is False
    assert map_account_exists_payload(None) is False


def test_rpc_client_get_signatures_for_address_uses_mapper() -> None:
    stub = _StubRpcClient({"get_signatures_for_address": _make_response(SIGNATURE_PAYLOAD)})
    client = RpcSolanaClient("https://api.devnet.example/", client=stub)

    signatures = client.get_signatures_for_address(REFERENCE_PUBKEY, limit=5)

    assert len(signatures) == 2
    assert signatures[0].signature == SIGNATURE_PAYLOAD[0]["signature"]
    assert stub.calls[0][0] == "get_signatures_for_address"
    args, kwargs = stub.calls[0][1], stub.calls[0][2]
    assert isinstance(args[0], Pubkey)
    assert kwargs.get("limit") == 5


def test_rpc_client_get_transaction_returns_mapped_record() -> None:
    stub = _StubRpcClient({"get_transaction": _make_response(TX_PAYLOAD)})
    client = RpcSolanaClient("https://api.devnet.example/", client=stub)

    record = client.get_transaction(TX_PAYLOAD["transaction"]["signatures"][0])

    assert record is not None
    assert record.signature == TX_PAYLOAD["transaction"]["signatures"][0]
    assert record.status == "confirmed"
    assert stub.calls[0][2].get("encoding") == "jsonParsed"
    assert stub.calls[0][2].get("max_supported_transaction_version") == 0


def test_rpc_client_get_transaction_missing_returns_none() -> None:
    stub = _StubRpcClient({"get_transaction": _make_response(None)})
    client = RpcSolanaClient("https://api.devnet.example/", client=stub)

    record = client.get_transaction(TX_PAYLOAD["transaction"]["signatures"][0])

    assert record is None


def test_rpc_client_account_exists_true_and_false() -> None:
    present = _StubRpcClient(
        {"get_account_info": _make_response({"context": {"slot": 1}, "value": {"lamports": 1}})}
    )
    absent = _StubRpcClient(
        {"get_account_info": _make_response({"context": {"slot": 1}, "value": None})}
    )

    assert (
        RpcSolanaClient("https://api.devnet.example/", client=present).account_exists(
            REFERENCE_PUBKEY
        )
        is True
    )
    assert (
        RpcSolanaClient("https://api.devnet.example/", client=absent).account_exists(
            REFERENCE_PUBKEY
        )
        is False
    )


def test_rpc_client_ata_derivation_matches_fake_vector() -> None:
    client = RpcSolanaClient("https://api.devnet.example/", client=_StubRpcClient({}))

    ata = client.get_associated_token_account(
        "7EYnhQoR9YM3N7UoaKRoA44Uy8JeaZV3qyouov87awMs", USDC_DEVNET_MINT
    )

    assert ata == "6Kd3Y1zFnh4ZA8sezGuURGJeHgqE31VsTuDuxkEBkuuD"


def test_rpc_client_wraps_underlying_errors_in_paywall_rpc_error() -> None:
    boom = RuntimeError("transport down")
    stub = _StubRpcClient({"get_signatures_for_address": boom})
    client = RpcSolanaClient("https://api.devnet.example/", client=stub)

    with pytest.raises(PaywallRpcError) as excinfo:
        client.get_signatures_for_address(REFERENCE_PUBKEY)

    assert excinfo.value.method == "get_signatures_for_address"
    assert excinfo.value.__cause__ is boom


def test_rpc_client_get_signatures_invalid_pubkey_raises_paywall_rpc_error() -> None:
    stub = _StubRpcClient({})
    client = RpcSolanaClient("https://api.devnet.example/", client=stub)

    with pytest.raises(PaywallRpcError):
        client.get_signatures_for_address("not-a-pubkey")
