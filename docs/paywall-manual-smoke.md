# Paywall Manual Smoke Test (Solana USDC Devnet)

This document describes the manual end-to-end smoke procedure for the Solana
USDC paywall against **Solana devnet**. It is the only sanctioned way to
exercise the real `RpcSolanaClient` end-to-end; CI must never call live RPC.

The flow is driven by `make paywall-demo`, which seeds a conversation with a
complete business schema, starts Streamlit with `VENTURESCOPE_SOLANA_REAL=1`,
and opens a headed Chromium browser already navigated to the payment modal.

## Prerequisites

Before starting, verify each item:

- A merchant wallet keypair that controls `VENTURESCOPE_MERCHANT_PUBKEY`. Keep
  the private key on your laptop only; never commit or paste it anywhere.
- Devnet **SOL** in the merchant wallet for rent and fees. Use the Solana
  devnet faucet: <https://faucet.solana.com/>.
- Devnet **USDC** in a payer wallet you control on a mobile device. Use the
  SPL token faucet: <https://spl-token-faucet.com/?token-name=USDC>.
- A mobile wallet (Phantom or Solflare) with the network switched to
  **Devnet** and the same payer wallet imported.
- E2E Postgres up and migrated:
  ```
  COMPOSE_FILE=infra/compose/docker-compose.e2e.yml make db-up migrate
  ```
- Playwright Chromium installed: `make browsers` (one-time).
- The two env vars exported in your shell:
  ```
  export VENTURESCOPE_MERCHANT_PUBKEY=<your merchant public key>
  export VENTURESCOPE_SOLANA_RPC_URL=https://api.devnet.solana.com
  ```

## Step 1 — Bootstrap the merchant ATA (one-time)

Confirm the merchant Associated Token Account (ATA) for the USDC mint exists.

```
make paywall-bootstrap
```

If the script reports the ATA is missing, create it once using the
`spl-token` CLI command printed in the error. The script intentionally never
signs or sends transactions.

## Step 2 — Run the live demo

```
make paywall-demo
```

What this does:

1. Inserts a fresh conversation + user/assistant messages + a fully populated
   `BusinessDocument` schema snapshot into the E2E Postgres so the Calculator
   tab renders all 16 locked panels.
2. Starts Streamlit on port `8800` with `VENTURESCOPE_SOLANA_REAL=1`,
   `VENTURESCOPE_FAKE_LLM=1`, and `VENTURESCOPE_FAKE_ROUTER_CLIENT=1` (the
   LLM is stubbed; only the paywall path is live).
3. Opens a headed Chromium browser, navigates to the seeded conversation,
   switches to **Calculator → MRR**, clicks **Unlock with USDC**, and waits
   for the payment modal to render.
4. Opens the Playwright Inspector and pauses — leave it alone.

## Step 3 — Pay with the mobile wallet

1. Open Phantom or Solflare on your phone, confirm it is on **Devnet**.
2. Scan the QR code from the browser tab.
3. Review the amount and the merchant ATA destination shown by the wallet.
4. Approve the transfer.

## Step 4 — Watch the unlock

- Devnet confirmation usually finishes in 1–5 s.
- The `@st.fragment(run_every=2.0)` polling fragment calls
  `service.verify_and_unlock(intent)` on every tick.
- Once the transaction is found and validated, the fragment calls
  `st.rerun()`, the modal closes automatically, and all six paid charts
  render in place of the locked panels.
- Total wait after approving: ~5–10 s.

**Do NOT click "Resume" in the Playwright Inspector** — the inspector is only
there to keep the browser open so you can watch the transition. Close the
browser window (or hit Resume) when you are done.

## Resuming a previous demo

If you closed the browser before the payment was detected but the transfer
already landed on-chain, re-run the demo against the same conversation
instead of seeding a new one:

```
make paywall-demo CONV=<conversation-uuid>
```

The script will reuse the existing pending intent. On first poll the verifier
finds the on-chain transaction, marks the intent confirmed, and the charts
unlock immediately.

## Troubleshooting

- **Wallet shows mainnet token, not devnet USDC** — your wallet is on the
  wrong cluster. Switch to Devnet in the wallet settings and re-scan the QR.
- **`PaywallRpcError: 'get_signatures_for_address' failed` repeatedly** — the
  public devnet endpoint is rate-limiting. Wait one minute or point
  `VENTURESCOPE_SOLANA_RPC_URL` at a private devnet RPC and retry.
- **`Merchant ATA missing` from bootstrap** — run the
  `spl-token create-account` command the script prints, then re-run Step 1.
- **QR scans but no unlock after 30 seconds** — confirm the transaction shows
  status `Confirmed` in a devnet explorer
  (<https://explorer.solana.com/?cluster=devnet>) and that the destination
  ATA matches the one printed by the bootstrap script. A `wrong_destination`
  or `amount_mismatch` rejection means the wallet picked an unexpected ATA
  or edited the amount.
- **Verifier never sees the transaction** — the payer wallet must include
  the reference pubkey in the transaction's account list. Solana Pay-
  compliant wallets do this automatically; if you sent a hand-crafted
  transfer, redo it through the QR flow.
- **Streamlit failed to start** — check `.demo-paywall.log` in the project
  root for the underlying error.
- **Modal closed but charts still locked** — refresh the page. The
  `unlocked_at` column on the conversation will be set; `is_unlocked()`
  returns True on the next render.

## Safety reminders

- This procedure is devnet-only. The settings validator rejects any
  mainnet/testnet URL and the pinned mint constant blocks accidental
  cross-cluster payment routing.
- Never paste a private key or seed phrase into the app, terminal output, or
  this repository. Wallet signing happens exclusively inside Phantom or
  Solflare on your phone.
- Treat captured RPC responses as sensitive; do not commit raw payloads or
  scrubbed transcripts.
