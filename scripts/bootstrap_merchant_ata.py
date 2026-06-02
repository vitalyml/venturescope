"""Idempotently bootstrap the merchant ATA for the paywall."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from solana.rpc.api import Client as RpcClient
from solders.pubkey import Pubkey
from solders.token.associated import get_associated_token_address

from venturescope.config import get_settings
from venturescope.paywall.client import FakeSolanaClient, SignatureInfo, SolanaClient, TxRecord

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FAKE_STATE_FILE = PROJECT_ROOT / ".omo" / "cache" / "merchant_ata_state.json"
MISSING_ATA_GUIDANCE = (
    "Merchant ATA missing. Create it manually with: "
    "spl-token create-account {mint} --owner {merchant_pubkey} --url {rpc_url}"
)


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    created: bool
    ata: str


class RpcSolanaClient(SolanaClient):
    def __init__(self, rpc_url: str) -> None:
        self._client = RpcClient(rpc_url)

    def get_signatures_for_address(
        self,
        reference_pubkey: str,
        limit: int = 25,
    ) -> list[SignatureInfo]:
        raise NotImplementedError("bootstrap script does not inspect signatures")

    def get_transaction(self, signature: str) -> TxRecord | None:
        raise NotImplementedError("bootstrap script does not inspect transactions")

    def get_associated_token_account(self, owner_pubkey: str, mint_pubkey: str) -> str:
        owner = Pubkey.from_string(owner_pubkey)
        mint = Pubkey.from_string(mint_pubkey)
        ata = get_associated_token_address(owner, mint)
        return str(ata)

    def account_exists(self, pubkey: str) -> bool:
        response = self._client.get_account_info(Pubkey.from_string(pubkey))
        return response.value is not None


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", choices=("real", "fake"), default="real")
    parser.add_argument("--rpc-url")
    parser.add_argument("--merchant-pubkey")
    parser.add_argument("--mint")
    parser.add_argument("--fake-state-file", type=Path, default=DEFAULT_FAKE_STATE_FILE)
    return parser.parse_args(argv)


def _load_fake_state(state_file: Path) -> set[str]:
    if not state_file.exists():
        return set()
    data = json.loads(state_file.read_text(encoding="utf-8"))
    ata_values = data.get("atas", [])
    if not isinstance(ata_values, list):
        raise ValueError(f"Invalid fake state file: {state_file}")
    return {str(value) for value in ata_values}


def _write_fake_state(state_file: Path, atas: set[str]) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"atas": sorted(atas)}
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=state_file.parent,
        prefix=f".{state_file.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temp_name = handle.name
    os.replace(temp_name, state_file)


def _bootstrap_fake(
    client: FakeSolanaClient, state_file: Path, merchant_pubkey: str, mint: str
) -> BootstrapResult:
    atas = _load_fake_state(state_file)
    ata = client.get_associated_token_account(merchant_pubkey, mint)
    if ata in atas:
        return BootstrapResult(created=False, ata=ata)
    atas.add(ata)
    _write_fake_state(state_file, atas)
    return BootstrapResult(created=True, ata=ata)


def _bootstrap_real(
    client: SolanaClient, rpc_url: str, merchant_pubkey: str, mint: str
) -> BootstrapResult:
    ata = client.get_associated_token_account(merchant_pubkey, mint)
    if client.account_exists(ata):
        return BootstrapResult(created=False, ata=ata)
    raise RuntimeError(
        MISSING_ATA_GUIDANCE.format(mint=mint, merchant_pubkey=merchant_pubkey, rpc_url=rpc_url)
    )


def _resolve_locked_value(name: str, cli_value: str | None, settings_value: str) -> str:
    resolved = settings_value.strip()
    if cli_value is None or not cli_value.strip():
        return resolved
    candidate = cli_value.strip()
    if candidate != resolved:
        raise ValueError(f"{name} override must match validated settings.")
    return resolved


def _resolve_optional_value(cli_value: str | None, settings_value: str | None) -> str | None:
    if cli_value is not None and cli_value.strip():
        return cli_value.strip()
    if settings_value is not None and settings_value.strip():
        return settings_value.strip()
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        settings = get_settings()
    except Exception as exc:
        print(f"settings error: {exc}", file=sys.stderr)
        return 2

    try:
        rpc_url = _resolve_locked_value("rpc-url", args.rpc_url, settings.solana_rpc_url)
        mint = _resolve_locked_value("mint", args.mint, settings.usdc_mint)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    merchant_pubkey = _resolve_optional_value(args.merchant_pubkey, settings.merchant_pubkey)

    if merchant_pubkey is None:
        print("merchant pubkey is required", file=sys.stderr)
        return 2

    try:
        if args.client == "fake":
            result = _bootstrap_fake(
                FakeSolanaClient(), args.fake_state_file, merchant_pubkey, mint
            )
            status = "created (fake)" if result.created else "exists"
            print(f"{status}: {result.ata}")
            return 0

        result = _bootstrap_real(RpcSolanaClient(rpc_url), rpc_url, merchant_pubkey, mint)
        status = "created" if result.created else "exists"
        print(f"{status}: {result.ata}")
        return 0
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
