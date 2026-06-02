"""Playwright E2E tests for the USDC paywall flow.

Strategy
--------
The Calculator tab's locked-chart panels only appear once the subscription
calculator produces a SUCCESS result, which requires all 16 INPUT_SPECS to be
non-None.  A fresh conversation never has a schema snapshot, so we seed one
directly into the E2E Postgres.  Navigating to ``?conv=<uuid>`` tells the app
to load that specific conversation without any chat interaction.

The Solana client is ``FakeSolanaClient`` by default (``VENTURESCOPE_SOLANA_REAL``
not set), so ``verify_and_unlock`` always returns ok=False until we patch the DB
row directly.  The confirmed-payment test writes the row, lets the 2-second
polling cycle pick it up, and waits for the locked panel to disappear.
"""

from __future__ import annotations

import time

import psycopg
from playwright.sync_api import Page, expect

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_E2E_DSN = "host=localhost port=5433 dbname=venturescope_e2e user=venture password=venture"

HISTORY_MARKER = "[data-testid='history-loaded']"
CALC_TAB = "Calculator"
LOCK_TEXT = "🔒 MRR is locked"
UNLOCK_BTN = "Unlock with USDC"
MODAL_PRICE_FRAGMENT = "USDC on Solana Devnet"
EXPANDER_LABEL = "Manual payment details"

_FAKE_SIG = "FakeE2EPaywallSig1111111111111111111111111111111111111111111111111"


# ---------------------------------------------------------------------------
# Page-level helpers
# ---------------------------------------------------------------------------


def _goto(page: Page, base_url: str, conv_id: str) -> None:
    page.goto(f"{base_url}/?conv={conv_id}")


def _wait_history(page: Page, timeout_ms: int = 15_000) -> str:
    marker = page.locator(HISTORY_MARKER).first
    marker.wait_for(state="attached", timeout=timeout_ms)
    return marker.get_attribute("data-conversation-id") or ""


def _open_calculator_tab(page: Page, timeout_ms: int = 15_000) -> None:
    page.get_by_role("tab", name=CALC_TAB).click()
    # The Calculator panel contains inner tabs; "Cash balance" is first so
    # "MRR" is hidden by default.  Click it to make the locked panel visible.
    mrr_inner = page.get_by_role("tab", name="MRR")
    mrr_inner.wait_for(state="visible", timeout=timeout_ms)
    mrr_inner.click()
    page.get_by_text(LOCK_TEXT).first.wait_for(state="visible", timeout=timeout_ms)


def _click_unlock(page: Page) -> None:
    page.get_by_role("button", name=UNLOCK_BTN).first.click()


def _wait_for_modal(page: Page, timeout_ms: int = 12_000) -> None:
    """Wait until the payment modal price text is visible."""
    page.get_by_text(MODAL_PRICE_FRAGMENT, exact=False).first.wait_for(
        state="visible", timeout=timeout_ms
    )


# ---------------------------------------------------------------------------
# DB helper
# ---------------------------------------------------------------------------


def _mark_confirmed(conv_id: str, timeout: float = 20.0) -> None:
    """Poll for a pending paywall_payments row, then mark it confirmed.

    Also sets ``conversations.unlocked_at`` so ``PaywallService.is_unlocked``
    returns True on the next render cycle.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        with psycopg.connect(_E2E_DSN) as conn:
            row = conn.execute(
                "SELECT reference_pubkey FROM paywall_payments "
                "WHERE conversation_id = %s AND status = 'pending' "
                "ORDER BY created_at DESC LIMIT 1",
                (conv_id,),
            ).fetchone()
            if row:
                ref = row[0]
                conn.execute(
                    "UPDATE paywall_payments "
                    "SET status = 'confirmed', payment_signature = %s "
                    "WHERE reference_pubkey = %s",
                    (_FAKE_SIG, ref),
                )
                conn.execute(
                    "UPDATE conversations "
                    "SET unlocked_at = now(), payment_signature = %s "
                    "WHERE id = %s",
                    (_FAKE_SIG, conv_id),
                )
                conn.commit()
                return
        time.sleep(0.5)
    raise TimeoutError(
        f"No pending paywall_payments row for conversation {conv_id} after {timeout}s"
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_locked_panels_appear_before_payment(
    streamlit_server: str, seeded_conversation: str, page: Page
) -> None:
    """Calculator tab shows locked chart panels and an Unlock button before any payment."""
    _goto(page, streamlit_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)

    expect(page.get_by_text(LOCK_TEXT).first).to_be_visible()
    expect(page.get_by_role("button", name=UNLOCK_BTN).first).to_be_visible()


def test_payment_modal_opens_with_qr(
    streamlit_server: str, seeded_conversation: str, page: Page
) -> None:
    """Clicking Unlock opens the payment modal with a QR image and devnet warning."""
    _goto(page, streamlit_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)
    _click_unlock(page)
    _wait_for_modal(page)

    # QR image rendered via st.image
    expect(page.locator("[data-testid='stImage'] img").first).to_be_visible(timeout=10_000)

    # Devnet warning present
    expect(page.get_by_text("Devnet", exact=False).first).to_be_visible(timeout=5_000)


def test_payment_modal_expander_shows_pubkeys(
    streamlit_server: str, seeded_conversation: str, page: Page
) -> None:
    """Manual payment details expander reveals merchant and reference pubkeys."""
    _goto(page, streamlit_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)
    _click_unlock(page)
    _wait_for_modal(page)

    expander = page.get_by_text(EXPANDER_LABEL)
    expect(expander).to_be_visible(timeout=5_000)
    expander.click()

    expect(page.get_by_text("Merchant pubkey:", exact=False)).to_be_visible(timeout=5_000)
    expect(page.get_by_text("Reference pubkey:", exact=False)).to_be_visible(timeout=5_000)


def test_payment_polling_shows_waiting_message(
    streamlit_server: str, seeded_conversation: str, page: Page
) -> None:
    """Polling fragment shows 'Waiting for payment…' while the intent is unconfirmed."""
    _goto(page, streamlit_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)
    _click_unlock(page)
    _wait_for_modal(page)

    # Default polling interval is 2 s; give it up to 8 s to appear.
    expect(page.get_by_text("Waiting for payment", exact=False)).to_be_visible(timeout=8_000)


def test_confirmed_payment_unlocks_charts(
    streamlit_server: str, seeded_conversation: str, page: Page
) -> None:
    """After the intent is confirmed in DB, the locked panels are replaced by charts.

    Flow:
    1. Open modal → FakeSolanaClient creates a paywall_payments DB row.
    2. Wait for the polling fragment to render its "Waiting…" caption (proves
       the DB row exists and polling is running).
    3. Directly update the DB row to ``status='confirmed'`` and set
       ``conversations.unlocked_at``.
    4. On the next polling cycle (~2 s) the service returns ok=True, the
       fragment calls ``st.rerun()``, and the locked panels disappear.
    """
    _goto(page, streamlit_server, seeded_conversation)
    _wait_history(page)
    _open_calculator_tab(page)
    _click_unlock(page)
    _wait_for_modal(page)

    # Polling must have started before we patch the DB.
    expect(page.get_by_text("Waiting for payment", exact=False)).to_be_visible(timeout=10_000)

    # Confirm payment in DB; next polling cycle returns ok=True.
    _mark_confirmed(seeded_conversation)

    # After st.rerun() the modal closes and is_unlocked returns True,
    # so the locked panel text is no longer in the DOM.
    expect(page.get_by_text(LOCK_TEXT)).not_to_be_visible(timeout=20_000)
