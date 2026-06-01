# Paywall Manual Smoke Test (Solana USDC Devnet)

This document describes the manual end-to-end smoke procedure for the Solana
USDC paywall against **Solana devnet**. It is the only sanctioned way to
exercise the real `RpcSolanaClient` end-to-end; CI must never call live RPC.

## Prerequisites

Before starting, verify each item:

- A merchant wallet keypair that controls `VENTURESCOPE_MERCHANT_PUBKEY`. Keep
  the private key on your laptop only; never commit or paste it anywhere.
- Devnet **SOL** in the merchant wallet for rent and fees. Use the Solana
  devnet faucet: <https://faucet.solana.com/>.
- Devnet **USDC** in a payer wallet you control on a mobile device. Use the
  Circle devnet faucet: <https://faucet.circle.com/>.
- A mobile wallet (Phantom or Solflare) with the network switched to
  **Devnet** and the same payer wallet imported.
- A populated `.env` with:
  - `VENTURESCOPE_SOLANA_CLUSTER=devnet`
  - `VENTURESCOPE_SOLANA_RPC_URL=https://api.devnet.solana.com`
  - `VENTURESCOPE_USDC_MINT=4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU`
  - `VENTURESCOPE_MERCHANT_PUBKEY=<your merchant public key>`
- Local Postgres up and migrations applied: `make db-up && make migrate`.

## Step 1 — Bootstrap the merchant ATA

Confirm the merchant Associated Token Account (ATA) for the USDC mint exists.

```
poetry run python -m scripts.bootstrap_merchant_ata --client real
```

If the script reports the ATA is missing, create it once using the
`spl-token` CLI command printed in the error. The script intentionally never
signs or sends transactions.

## Step 2 — Launch the app against real devnet

Start Streamlit with the real RPC client enabled:

```
VENTURESCOPE_SOLANA_REAL=1 poetry run streamlit run src/venturescope/app.py
```

Open the local URL printed in the terminal (typically
`http://localhost:8501`).

## Step 3 — Open the paywall and capture the QR

1. Create a new conversation and exchange enough messages to surface the
   Calculator tab.
2. Navigate to **Calculator → MRR**.
3. Click **Unlock**.
4. The UI renders a Solana Pay QR code and a textual `solana:` URI for the
   pending intent.

## Step 4 — Pay with the mobile wallet

1. Open Phantom or Solflare on your phone.
2. Confirm the wallet network selector is set to **Devnet**.
3. Scan the QR code from the browser tab.
4. Review the amount and the merchant ATA destination shown by the wallet.
5. Approve the transfer.

## Step 5 — Verify unlock

1. Within roughly five seconds the verifier should mark the conversation
   unlocked.
2. The Calculator UI should refresh and all six paid tabs should render.
3. Re-running the same Unlock flow on the same conversation must remain
   unlocked (idempotency) and must not double-charge.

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
  (<https://explorer.solana.com/?cluster=devnet>) and that the destination ATA
  matches the one printed by the bootstrap script. A `wrong_destination` or
  `amount_mismatch` rejection means the wallet picked an unexpected ATA or
  edited the amount.
- **Verifier never sees the transaction** — the payer wallet must include the
  reference pubkey in the transaction's account list. Solana Pay-compliant
  wallets do this automatically; if you sent a hand-crafted transfer, redo it
  through the QR flow.
- **`PaywallRpcError` on `account_exists`** — most often a bad RPC URL or
  network error. Re-check `VENTURESCOPE_SOLANA_RPC_URL` and your network.

## Safety reminders

- This procedure is devnet-only. The settings validator rejects any
  mainnet/testnet URL and the pinned mint constant blocks accidental
  cross-cluster payment routing.
- Never paste a private key or seed phrase into the app, terminal output, or
  this repository. Wallet signing happens exclusively inside Phantom or
  Solflare on your phone.
- Treat captured RPC responses as sensitive; do not commit raw payloads or
  scrubbed transcripts.
