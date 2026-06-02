"""E2E Playwright tests for the USDC paywall against REAL Solana devnet.

These tests mirror the five scenarios in test_paywall.py but submit an actual
on-chain USDC transfer instead of patching the database directly.

Required env vars (tests are automatically skipped if any are absent):

    VENTURESCOPE_SOLANA_RPC_URL   — devnet RPC, e.g. https://api.devnet.solana.com
    VENTURESCOPE_MERCHANT_PUBKEY  — 44-char base58 pubkey that receives USDC
    TEST_PAYER_KEYPAIR            — JSON array of 64 ints (raw keypair bytes)
    TEST_SENDER_ATA               — base58 USDC ATA of the payer wallet on devnet

Never run these in CI or against mainnet/testnet endpoints.
Devnet confirmation typically takes 1-5 s; the unlock assertion allows 60 s.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterator

import pytest
from playwright.sync_api import Page, expect

from tests.e2e.conftest import PROJECT_ROOT, _e2e_env, _wait_for_health
from tests.e2e.test_paywall import (
    EXPANDER_LABEL,
    LOCK_TEXT,
    UNLOCK_BTN,
    _goto,
    _open_calculator_tab,
    _wait_for_modal,
    _wait_history,
)

# ---------------------------------------------------------------------------
# Skip guard
# ---------------------------------------------------------------------------

_DEVNET_REQUIRED = [
    "VENTURESCOPE_SOLANA_RPC_URL",
    "VENTURESCOPE_MERCHANT_PUBKEY",
    "TEST_PAYER_KEYPAIR",
    "TEST_SENDER_ATA",
]

pytestmark = pytest.mark.skipif(
    any(os.getenv(v) is None for v in _DEVNET_REQUIRED),
    reason="Devnet payment tests skipped — set: " + ", ".join(_DEVNET_REQUIRED),
)

# ---------------------------------------------------------------------------
# Devnet Streamlit server
# ---------------------------------------------------------------------------

_DEVNET_PORT = 8798
_DEVNET_HEALTH_URL = f"http://localhost:{_DEVNET_PORT}/_stcore/health"
_DEVNET_BASE_URL = f"http://localhost:{_DEVNET_PORT}"


@pytest.fixture(scope="session")
def devnet_server(pg_ready: None) -> Iterator[str]:  # noqa: ARG001
    """Session-scoped Streamlit on port 8798 with VENTURESCOPE_SOLANA_REAL=1."""
    env = _e2e_env()
    env.setdefault("VENTURESCOPE_ROUTER", "fixed:generic")
    env.setdefault("VENTURESCOPE_FAKE_LLM", "1")
    env.setdefault("VENTURESCOPE_FAKE_ROUTER_CLIENT", "1")
    env["VENTURESCOPE_SOLANA_REAL"] = "1"
    env["VENTURESCOPE_SOLANA_RPC_URL"] = os.environ["VENTURESCOPE_SOLANA_RPC_URL"]
    env["VENTURESCOPE_MERCHANT_PUBKEY"] = os.environ["VENTURESCOPE_MERCHANT_PUBKEY"]
    env["PYTHONUNBUFFERED"] = "1"

    poetry_bin = shutil.which("poetry") or str(PROJECT_ROOT.parent / ".local/bin/poetry")
    log_path = PROJECT_ROOT / ".e2e-devnet.log"
    log_handle = log_path.open("wb")
    proc = subprocess.Popen(  # noqa: S603
        [
            poetry_bin,
            "run",
            "streamlit",
            "run",
            "src/venturescope/app.py",
            "--server.headless=true",
            f"--server.port={_DEVNET_PORT}",
            "--server.runOnSave=false",
            "--browser.gatherUsageStats=false",
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )

    try:
        if not _wait_for_health(_DEVNET_HEALTH_URL, timeout=30.0):
            log_handle.flush()
            try:
                out = log_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                out = ""
            proc.terminate()
            proc.wait(timeout=10)
            raise RuntimeError(f"Devnet Streamlit failed to start:\n{out}")
        yield _DEVNET_BASE_URL
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_handle.close()


# ---------------------------------------------------------------------------
# Devnet payment helpers
# ---------------------------------------------------------------------------

_USDC_DEVNET_MINT = "4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU"
_USDC_DECIMALS = 6
_TOKEN_PROGRAM_ID = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"


def _read_reference_pubkey(page: Page) -> str:
    """Return the reference pubkey from an already-opened payment modal expander.

    st.write(f"Reference pubkey: `{ref}`") renders as <p>...<code>ABC</code></p>.
    """
    return (
        page.locator("p", has_text="Reference pubkey:")
        .locator("code")
        .inner_text(timeout=5_000)
    )


def _send_devnet_usdc_payment(*, reference_pubkey: str, amount_atomic: int = 10_000) -> str:
    """Build and submit a Solana Pay-compliant USDC transfer on devnet.

    Appends reference_pubkey as a readonly non-signer account so that
    RpcSolanaClient.get_signatures_for_address can locate the transaction.

    Returns the confirmed transaction signature.
    """
    from solana.rpc.api import Client
    from solana.rpc.commitment import Confirmed
    from solana.rpc.types import TxOpts
    from solders.instruction import AccountMeta, Instruction
    from solders.keypair import Keypair
    from solders.message import Message
    from solders.pubkey import Pubkey
    from solders.signature import Signature
    from solders.token.associated import get_associated_token_address
    from solders.transaction import Transaction
    from spl.token.instructions import TransferCheckedParams, transfer_checked

    rpc_url = os.environ["VENTURESCOPE_SOLANA_RPC_URL"]
    sender_ata = os.environ["TEST_SENDER_ATA"]
    merchant_pubkey_str = os.environ["VENTURESCOPE_MERCHANT_PUBKEY"]

    rpc = Client(rpc_url, commitment=Confirmed)
    payer = Keypair.from_bytes(bytes(json.loads(os.environ["TEST_PAYER_KEYPAIR"])))

    merchant_ata = str(
        get_associated_token_address(
            Pubkey.from_string(merchant_pubkey_str),
            Pubkey.from_string(_USDC_DEVNET_MINT),
        )
    )

    # Build SPL transfer_checked instruction
    base_ix = transfer_checked(
        TransferCheckedParams(
            program_id=Pubkey.from_string(_TOKEN_PROGRAM_ID),
            source=Pubkey.from_string(sender_ata),
            mint=Pubkey.from_string(_USDC_DEVNET_MINT),
            dest=Pubkey.from_string(merchant_ata),
            owner=payer.pubkey(),
            amount=amount_atomic,
            decimals=_USDC_DECIMALS,
        )
    )

    # Append reference pubkey as readonly non-signer (Solana Pay spec)
    ix = Instruction(
        program_id=base_ix.program_id,
        accounts=list(base_ix.accounts) + [
            AccountMeta(
                pubkey=Pubkey.from_string(reference_pubkey),
                is_signer=False,
                is_writable=False,
            )
        ],
        data=base_ix.data,
    )

    blockhash = rpc.get_latest_blockhash().value.blockhash
    msg = Message.new_with_blockhash([ix], payer.pubkey(), blockhash)
    tx = Transaction([payer], msg, blockhash)

    resp = rpc.send_transaction(
        tx,
        opts=TxOpts(skip_preflight=False, preflight_commitment=Confirmed),
    )
    sig = str(resp.value)
    rpc.confirm_transaction(
        Signature.from_string(sig),
        commitment=Confirmed,
        sleep_seconds=1.0,
    )
    return sig


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_locked_panels_appear_before_payment_devnet(
    devnet_server: str, seeded_conversation: str, page: Page
) -> None:
    """Calculator tab shows locked panels when the real RPC client is active."""
    _goto(page, devnet_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)

    expect(page.get_by_text(LOCK_TEXT).first).to_be_visible()
    expect(page.get_by_role("button", name=UNLOCK_BTN).first).to_be_visible()


def test_payment_modal_opens_with_qr_devnet(
    devnet_server: str, seeded_conversation: str, page: Page
) -> None:
    """Unlock button opens the payment modal with a QR image (real RPC client)."""
    _goto(page, devnet_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)
    page.get_by_role("button", name=UNLOCK_BTN).first.click()
    _wait_for_modal(page)

    expect(page.locator("[data-testid='stImage'] img").first).to_be_visible(timeout=10_000)
    expect(page.get_by_text("Devnet", exact=False).first).to_be_visible(timeout=5_000)


def test_payment_modal_expander_shows_pubkeys_devnet(
    devnet_server: str, seeded_conversation: str, page: Page
) -> None:
    """Manual payment details expander shows merchant and reference pubkeys."""
    _goto(page, devnet_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)
    page.get_by_role("button", name=UNLOCK_BTN).first.click()
    _wait_for_modal(page)

    expander = page.get_by_text(EXPANDER_LABEL)
    expect(expander).to_be_visible(timeout=5_000)
    expander.click()

    expect(page.get_by_text("Merchant pubkey:", exact=False)).to_be_visible(timeout=5_000)
    expect(page.get_by_text("Reference pubkey:", exact=False)).to_be_visible(timeout=5_000)


def test_payment_polling_shows_waiting_devnet(
    devnet_server: str, seeded_conversation: str, page: Page
) -> None:
    """Polling fragment shows 'Waiting for payment…' while no tx is on-chain."""
    _goto(page, devnet_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)
    page.get_by_role("button", name=UNLOCK_BTN).first.click()
    _wait_for_modal(page)

    expect(page.get_by_text("Waiting for payment", exact=False)).to_be_visible(timeout=8_000)


def test_real_usdc_payment_unlocks_charts(
    devnet_server: str, seeded_conversation: str, page: Page
) -> None:
    """Submit a real USDC transfer on Solana devnet; confirm the charts unlock.

    1. Open modal → intent created in DB with unique reference_pubkey.
    2. Expand 'Manual payment details' and capture reference_pubkey.
    3. Send SPL transfer_checked on devnet with reference_pubkey as account.
    4. RpcSolanaClient.get_signatures_for_address finds the confirmed tx.
    5. PaymentVerifier validates amount/mint/recipient, marks confirmed.
    6. Polling fragment calls st.rerun(); locked panel text disappears.
    """
    _goto(page, devnet_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)
    page.get_by_role("button", name=UNLOCK_BTN).first.click()
    _wait_for_modal(page)

    # Confirm polling has started before we read the reference pubkey
    expect(page.get_by_text("Waiting for payment", exact=False)).to_be_visible(timeout=10_000)

    page.get_by_text(EXPANDER_LABEL).click()
    reference_pubkey = _read_reference_pubkey(page)
    assert reference_pubkey, "Reference pubkey not found in modal expander"

    # Submit real USDC on devnet (0.01 USDC = 10 000 atomic units by default)
    _send_devnet_usdc_payment(reference_pubkey=reference_pubkey)

    # RpcSolanaClient polls every 2 s; devnet confirmation ~1-5 s; allow 60 s total
    expect(page.get_by_text(LOCK_TEXT)).not_to_be_visible(timeout=60_000)
