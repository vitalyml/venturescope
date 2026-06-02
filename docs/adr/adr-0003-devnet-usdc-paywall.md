---
title: "ADR-0003: Implement Devnet-only USDC Paywall via Solana Pay"
status: "Accepted"
date: "2026-05-29"
authors: "VentureScope maintainers"
tags: ["architecture", "decision", "paywall", "solana", "usdc"]
supersedes: ""
superseded_by: ""
---

# ADR-0003: Implement Devnet-only USDC Paywall via Solana Pay

## Status

Proposed | **Accepted** | Rejected | Superseded | Deprecated

## Context

VentureScope aims to demonstrate how AI-agentic modeling can be paired with modern payment rails. We need a way to gate premium features (e.g., advanced charts and projections) behind a small payment.

Technical constraints and requirements:
- **Safety**: The implementation must be strictly limited to Solana Devnet to prevent accidental real-money loss in an experimental modeling tool.
- **Explainability**: The paywall flow should be as transparent as the financial models.
- **No Auth**: The system should not require user accounts; payments are tied to `Conversation` IDs.
- **Efficiency**: Payment verification should be fast and asynchronous (polling/reconciliation).

## Decision

Implement a per-conversation paywall using Solana Pay and Devnet USDC.

Key architectural choices:
- **Service Facade**: `PaywallService` coordinates intent creation, QR rendering, and verification. It is the single entry point for UI and Manager layers.
- **Stateless Verification**: `PaymentVerifier` implements the Solana Pay reference-pubkey pattern. It does not store state; it queries the blockchain via a `SolanaClient` and validates transaction instructions against the expected intent.
- **Provider Neutrality**: Use a `SolanaClient` Protocol to allow easy switching between `RpcSolanaClient` (real devnet) and `FakeSolanaClient` (simulated local mode).
- **Merchant ATA Bootstrap**: The merchant must have an initialized Associated Token Account (ATA) for USDC on devnet. We provide a bootstrap script and `Makefile` target to verify/guide this setup.
- **Reconciliation**: Pending payments are reconciled best-effort when a conversation is loaded (`ConversationManager.load_history`), ensuring users who paid but closed their tab eventually get unlocked.

## Consequences

### Positive

- **POS-001**: Clean separation of blockchain logic from application logic through the `SolanaClient` seam and `PaywallService` facade.
- **POS-002**: No user account management required; payment is tied to the unique conversation thread.
- **POS-003**: Native support for both simulated (fast testing) and real (devnet demonstration) modes via `VENTURESCOPE_SOLANA_REAL`.
- **POS-004**: Log redaction in `LoggingSolanaClient` ensures no full public keys or signatures leak into application logs.

### Negative

- **NEG-001**: Locked to Solana Devnet; moving to Mainnet would require significant security audits and a different key management strategy.
- **NEG-002**: Users can lose access to paid conversations if they clear browser local storage (losing the conversation UUID), as there is no account-based recovery.
- **NEG-003**: Polling-based UI depends on Streamlit fragments and fragments' ability to re-run on a timer.

## Alternatives Considered

### Alternative 1: Use Mainnet/Testnet Solana

- **ALT-001**: **Description**: Allow the paywall to point at any Solana cluster.
- **ALT-002**: **Rejection Reason**: Rejected for safety. VentureScope is an experimental tool; risking real user funds or using unstable testnets is against the "explainable modeling" ethos. Devnet USDC is stable enough for demonstration without financial risk.

### Alternative 2: Stripe/Traditional Fiat

- **ALT-003**: **Description**: Use a traditional payment processor.
- **ALT-004**: **Rejection Reason**: Rejected because we wanted to demonstrate the synergy between AI agents and programmable money (crypto) without the overhead of merchant accounts, KYC, and centralized gatekeepers.

## Implementation Notes

- **IMP-001**: Every paywall intent uses a unique, transient "reference pubkey" to find the specific transfer on-chain without scanning the entire merchant history.
- **IMP-002**: The system only tracks `payment_signature` and `unlocked_at` once verified; it does not store user wallet addresses.
- **IMP-003**: A dedicated migration `0003_add_paywall` adds `paywall_payments` and `conversations.unlocked_at` columns.
- **IMP-004**: Verification polling uses `@st.fragment(run_every=2.0)` in the UI to keep the main script responsive.

## References

- **REF-001**: Solana Pay Specification: `https://docs.solanapay.com/`
- **REF-002**: Manual Smoke Test Doc: `docs/paywall-manual-smoke.md`
- **REF-003**: Paywall Contract ADR: `docs/adr/adr-0003-devnet-usdc-paywall.md`
