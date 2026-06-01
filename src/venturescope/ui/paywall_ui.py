from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING
from uuid import UUID

import streamlit as st

if TYPE_CHECKING:
    from venturescope.config import Settings
    from venturescope.paywall.service import PaywallService


def render_locked_panel(panel_name: str, on_unlock_click: Callable[[], None]) -> None:
    """Render a placeholder and an unlock CTA for a gated panel."""
    with st.container(border=True):
        st.subheader(f"🔒 {panel_name} is locked", anchor=False)
        st.caption("Unlock premium charts for this conversation with USDC on Solana devnet.")
        
        if st.button("Unlock with USDC", type="primary", key=f"unlock_{panel_name}"):
            on_unlock_click()
            
        st.warning("This is a devnet environment. Use devnet USDC only.", icon="⚠️")

@st.dialog("Unlock with USDC")
def render_payment_modal(
    service: PaywallService, conversation_id: UUID, settings: Settings
) -> None:
    """Render a modal with QR code and polling fragment to complete payment."""
    st.subheader(f"Pay {settings.paywall_price_usdc} USDC on Solana Devnet", anchor=False)
    st.error("Set your wallet to Solana **Devnet** — mainnet payments are lost.", icon="⚠️")

    intent = service.get_or_create_pending_intent(conversation_id)
    png = service.render_qr(intent)

    st.image(
        png, caption=f"Scan with Phantom or Solflare ({settings.paywall_price_usdc} USDC)"
    )

    with st.expander("Manual payment details"):
        st.write(f"Merchant pubkey: `{settings.merchant_pubkey}`")
        st.write(f"Exact amount (atomic): `{intent.amount_atomic}`")
        st.write(f"Reference pubkey: `{intent.reference_pubkey}`")

    st.caption(
        "Compatible wallets: Phantom, Solflare. "
        "Custodial wallets (Coinbase, Binance) typically don't support Solana Pay."
    )

    @st.fragment(run_every=settings.paywall_polling_seconds)
    def _poll() -> None:
        poll_key = f"paywall_polled_until_{intent.reference_pubkey}"
        current_polled = st.session_state.get(poll_key, 0.0)

        if current_polled > settings.paywall_polling_timeout_seconds:
            st.error("Payment not detected within timeout. If you've paid, refresh the page.")
            return

        result = service.verify_and_unlock(intent)
        if result.ok:
            sig = result.signature[:8] if result.signature else ""
            st.success(f"✅ Payment confirmed! Signature: {sig}…")
            st.session_state["paywall_modal_open"] = False
            st.rerun()
        else:
            st.caption(f"Waiting for payment… ({result.rejection_reason or 'pending'})")
            st.session_state[poll_key] = current_polled + settings.paywall_polling_seconds

    _poll()
