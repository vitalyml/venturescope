from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from venturescope.paywall import USDC_DEVNET_MINT
from venturescope.paywall.client import FakeSolanaClient

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "bootstrap_merchant_ata.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("bootstrap_merchant_ata", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_settings(module, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        module,
        "get_settings",
        lambda: type(
            "Settings",
            (),
            {
                "solana_rpc_url": "https://api.devnet.solana.com",
                "merchant_pubkey": "11111111111111111111111111111111",
                "usdc_mint": USDC_DEVNET_MINT,
            },
        )(),
    )


def test_fake_mode_is_idempotent_across_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_module()
    _write_settings(module, monkeypatch)
    state_file = tmp_path / "merchant_ata.json"

    first = module.main(
        [
            "--client",
            "fake",
            "--fake-state-file",
            str(state_file),
            "--merchant-pubkey",
            "11111111111111111111111111111111",
            "--mint",
            USDC_DEVNET_MINT,
        ]
    )
    second = module.main(
        [
            "--client",
            "fake",
            "--fake-state-file",
            str(state_file),
            "--merchant-pubkey",
            "11111111111111111111111111111111",
            "--mint",
            USDC_DEVNET_MINT,
        ]
    )

    assert first == 0
    assert second == 0
    first_out = capsys.readouterr().out
    assert "created (fake):" in first_out
    assert "exists:" in first_out

    payload = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(payload["atas"]) == 1


def test_fake_state_seeded_returns_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    module = _load_module()
    _write_settings(module, monkeypatch)
    state_file = tmp_path / "merchant_ata.json"
    ata = FakeSolanaClient().get_associated_token_account(
        "11111111111111111111111111111111",
        USDC_DEVNET_MINT,
    )
    state_file.write_text(json.dumps({"atas": [ata]}), encoding="utf-8")

    exit_code = module.main(
        [
            "--client",
            "fake",
            "--fake-state-file",
            str(state_file),
            "--merchant-pubkey",
            "11111111111111111111111111111111",
            "--mint",
            USDC_DEVNET_MINT,
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "exists" in captured.out


def test_real_mode_missing_ata_shows_spl_token_guidance(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    module = _load_module()
    _write_settings(module, monkeypatch)

    class MissingAtaClient:
        def __init__(self, rpc_url: str) -> None:
            self.rpc_url = rpc_url

        def get_associated_token_account(self, owner_pubkey: str, mint_pubkey: str) -> str:
            return "ata-derived"

        def account_exists(self, pubkey: str) -> bool:
            return False

    monkeypatch.setattr(module, "RpcSolanaClient", MissingAtaClient)

    exit_code = module.main(
        [
            "--client",
            "real",
            "--rpc-url",
            "https://api.devnet.solana.com",
            "--merchant-pubkey",
            "11111111111111111111111111111111",
            "--mint",
            USDC_DEVNET_MINT,
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert (
        captured.err.strip()
        == "Merchant ATA missing. Create it manually with: spl-token create-account "
        "4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU --owner 11111111111111111111111111111111 "
        "--url https://api.devnet.solana.com"
    )


def test_settings_failure_stops_before_rpc(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    module = _load_module()

    def fail_settings() -> object:
        raise RuntimeError("bad settings")

    class ForbiddenClient:
        def __init__(self, rpc_url: str) -> None:
            raise AssertionError("rpc should not be initialized")

    monkeypatch.setattr(module, "get_settings", fail_settings)
    monkeypatch.setattr(module, "RpcSolanaClient", ForbiddenClient)

    exit_code = module.main(["--client", "real"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "settings error: bad settings" in captured.err


def test_cli_overrides_cannot_bypass_settings_guards(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    module = _load_module()
    _write_settings(module, monkeypatch)

    class ForbiddenClient:
        def __init__(self, rpc_url: str) -> None:
            raise AssertionError("rpc should not be initialized")

    monkeypatch.setattr(module, "RpcSolanaClient", ForbiddenClient)

    exit_code = module.main(
        [
            "--client",
            "real",
            "--rpc-url",
            "https://api.mainnet-beta.solana.com",
            "--mint",
            "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
            "--merchant-pubkey",
            "11111111111111111111111111111111",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "rpc-url override must match validated settings." in captured.err
