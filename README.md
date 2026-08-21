# VentureScope

> [!TIP]
> Live demo: **[venturecalculator.online](https://venturecalculator.online/)**

> [!IMPORTANT]
> Current product scope: VentureScope currently supports **only the subscription / recurring business model** end to end. The router recognizes multiple revenue profiles, but the implemented calculator and calculator UI are currently limited to `subscription_recurring`.

VentureScope is an application for explainable startup financial modeling. It turns a rough business idea into a structured `BusinessDocument` and a runnable financial model through guided conversation, profile-aware planning, search-backed evidence gathering, and deterministic calculators.

The current app exposes two user surfaces in one process:

- **Chat** for collecting and refining business inputs
- **Calculator** for running the current subscription/recurring model from the latest saved business document, with premium views unlocked by an on-chain USDC payment

## What makes it different

- **Every number carries its derivation.** A parameter is never a bare float. It records provenance, confidence, currency, and how it was assembled: Level-1 `components` summed into a total, or a Level-2 `formula` — free arithmetic over separately grounded variables (ADR-0006). A user can open any KPI and walk it down to the sources it rests on.
- **Evidence is researched, not hallucinated.** The search subagent runs grounded web search, fetches the top sources, extracts each one independently, converts currencies, then reduces to a single value with the full list of supporting URLs. Results are cached in Postgres across conversations.
- **The math is deterministic.** No LLM touches arithmetic. The calculator is pure Python: monthly projections, tornado sensitivity, Monte Carlo. When an input is missing or unsourced it returns `BLOCKED` with explicit errors instead of inventing a plausible number.
- **Payment rails are on-chain.** Premium calculator views are gated by a per-conversation Solana Pay paywall in devnet USDC — QR to wallet, verified against the chain by reference pubkey, no user accounts. See [Crypto paywall](#crypto-paywall-solana-pay--devnet-usdc).
- **State ownership is explicit.** Durable product records live in the `public` schema; runtime workflow state lives in the LangGraph checkpointer. The two are never merged or reconstructed from each other.

## Idea

VentureScope is built around a simple workflow:

1. A user describes a business idea in plain English.
2. The router classifies the revenue model or asks clarifying questions until it can.
3. The planner fills the business document field by field using user answers, web-backed evidence, and deterministic calculator outputs.
4. The latest persisted business document can be inspected and reused in the calculator tab for projections, charts, and Monte Carlo analysis.

The goal is not just to produce numbers, but to make the path from idea to projection inspectable and explainable.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI["Streamlit UI<br/>src/venturescope/app.py"]
    UI --> CM["ConversationManager<br/>src/venturescope/conversation/manager.py"]
    CM --> G["Outer LangGraph<br/>route_if_needed → planner_step → persist"]

    G --> R["Router<br/>src/venturescope/router/"]
    G --> P["Planner subgraph<br/>src/venturescope/planner/"]

    P --> S["Search subagent<br/>src/venturescope/search/"]
    P --> C["BusinessDocument contracts<br/>src/venturescope/contracts/"]
    P --> Calc["Deterministic calculators<br/>src/venturescope/calculators/"]
    UI --> PW["Paywall (Solana Pay)<br/>src/venturescope/paywall/"]
    PW --> SOL[("Solana devnet<br/>USDC")]

    subgraph PG[PostgreSQL]
        Public["public schema<br/>conversations, messages,<br/>schema snapshots, search cache"]
        Lang["langgraph schema<br/>checkpointed workflow state"]
    end

    CM --> Public
    G --> Lang
    S --> Public
    PW --> Public
```

Key architectural points:

- The Streamlit app provides sidebar conversation history, a settings view for search runtime knobs, a chat workflow, and a calculator tab once a conversation has user data.
- `ConversationManager` is the boundary between SQL persistence and LangGraph runtime state.
- The outer conversation graph is intentionally linear: `route_if_needed -> planner_step -> persist`.
- The router is an internal agentic subsystem that classifies a business into a revenue profile or returns an unresolved result with reasoning.
- The planner is a nested LangGraph subgraph that acquires one field at a time, validates evidence, asks focused follow-up questions, and can trigger calculator work.
- `src/venturescope/contracts/` is the canonical business-document layer. `src/venturescope/schema/` remains the compatibility layer plus profile JSON definitions.
- PostgreSQL is split into two ownership domains: durable product data in `public`, runtime checkpoints in `langgraph`.

## Main components

| Path | Role |
| --- | --- |
| `src/venturescope/app.py` | Streamlit runtime entry point and top-level UI composition |
| `src/venturescope/conversation/` | Turn orchestration, checkpointer setup, outer LangGraph workflow |
| `src/venturescope/router/` | Agentic revenue-model classification dialog and calibration tools |
| `src/venturescope/planner/` | Nested planner subgraph for field acquisition, validation, and user interrupts |
| `src/venturescope/search/` | Search subagent for web-backed field evidence with a Postgres cache |
| `src/venturescope/contracts/` | Canonical `BusinessDocument`, field docs, and patch ownership rules |
| `src/venturescope/schema/` | Compatibility exports and profile JSON definitions |
| `src/venturescope/calculators/` | Deterministic financial calculators, currently centered on subscription/recurring modeling |
| `src/venturescope/ui/` | Calculator UI, charts, and the sidebar search settings panel |
| `src/venturescope/paywall/` | Solana Pay devnet USDC paywall: payment intents, QR rendering, on-chain verification |
| `src/venturescope/db/` | SQLAlchemy models, repositories, engine, and Alembic-managed persistence |
| `src/venturescope/llm/` | OpenAI/Gemini-backed LLM abstractions, fake clients, and logging decorators |
| `src/venturescope/observability/` | Logging configuration and runtime observability |
| `src/venturescope/extraction/` | Legacy extraction and merge utilities still used by tests and schema flows |
| `tests/` | Unit, integration, and Playwright end-to-end coverage |

## Crypto paywall (Solana Pay + devnet USDC)

Six calculator chart tabs — MRR, Subscribers, Net cash flow, both tornado views, and Monte Carlo — are gated behind a small USDC payment on Solana devnet. The flow has no user accounts: a payment is bound to a `conversation_id`.

1. `PaywallService` creates a payment intent with a unique Solana Pay **reference pubkey**.
2. The UI renders the intent as a Solana Pay URI and QR code; the user pays from any compatible wallet.
3. `PaymentVerifier` polls the chain for a transaction carrying that reference and validates its instructions against the expected mint, recipient, and amount. Verification is stateless — the chain is the source of truth.
4. If the user closes the tab mid-payment, the unlock is reconciled best-effort the next time the conversation is loaded.

Safety and development:

- **Devnet only, enforced in code.** `Settings` validators reject any cluster other than `devnet` and any non-devnet RPC URL, so the experimental modeling tool cannot move real money.
- **Offline development.** `VENTURESCOPE_SOLANA_REAL=0` swaps `RpcSolanaClient` for `FakeSolanaClient`, simulating payments with no network access. Both satisfy the same `SolanaClient` protocol.
- **Configuration** lives under `VENTURESCOPE_PAYWALL_*` / `VENTURESCOPE_SOLANA_*` in `.env.example` — price, confirmation level, polling interval and timeout, intent TTL.

```bash
make paywall-bootstrap   # verify/create the merchant Associated Token Account on devnet
make paywall-demo        # live devnet demo: seeds a conversation and opens the payment modal
```

The merchant pubkey must own an initialized USDC Associated Token Account on devnet before payments can be received; `make paywall-bootstrap` checks this and walks through the fix. Manual verification steps are in `docs/paywall-manual-smoke.md`, the rationale in `docs/adr/adr-0003-devnet-usdc-paywall.md`.

## How to run locally

### Prerequisites

- Python 3.12
- Poetry
- Docker with Docker Compose
- `OPENAI_API_KEY` for normal LLM-backed runs
- `GOOGLE_API_KEY` if you want live grounded web search when the search subagent is used

All Python commands in this repository are expected to run through Poetry.

### Setup

1. Install dependencies:

   ```bash
   make install
   ```

2. Create a local environment file and fill in the keys you need:

   ```bash
   cp .env.example .env
   ```

3. Start Postgres and apply migrations:

   ```bash
   make db-up
   make migrate
   ```

4. Start the app:

   ```bash
   make run
   ```

`make run` starts the dev database first and then launches Streamlit with `src/venturescope/app.py`. Open the URL shown in the terminal, usually `http://localhost:8501`.

### Useful local modes

- For a normal run, set `OPENAI_API_KEY` in `.env`.
- For deterministic local or test-style runs, enable fake mode with `VENTURESCOPE_FAKE_LLM=1` and `VENTURESCOPE_FAKE_ROUTER_CLIENT=1`.
- The paywall runs against simulated payments by default (`VENTURESCOPE_SOLANA_REAL=0`); set it to `1` to hit real devnet RPC. See [Crypto paywall](#crypto-paywall-solana-pay--devnet-usdc).
- The web-search subagent is configured via `VENTURESCOPE_SEARCH_*` variables (model tiers, parallelism, tool-call ceiling, cache TTL). All defaults live in `src/venturescope/search/config.py` (`SearchSettings`); see `.env.example` for the full list. `GOOGLE_API_KEY` (and optional `GOOGLE_API_KEY_FALLBACK[_N]` rotation slots) powers the grounded web search through Gemini ADK.

## Common development commands

```bash
make help         # list available make targets
make lint         # ruff check ., ruff format --check ., mypy src
make test         # pytest -q (tests/e2e is excluded by default)
make browsers     # install Chromium for Playwright
make e2e          # run Playwright smoke tests against the live app + Postgres
make db-down      # stop the dev Postgres container
make db-reset     # wipe the dev Postgres volume
make c4-render    # render docs/c4 PlantUML diagrams
make paywall-bootstrap  # verify the merchant USDC ATA on devnet
make paywall-demo       # live devnet paywall demo
make lock         # regenerate poetry.lock
```

Router-specific utilities:

```bash
poetry run venturescope-router       # manual router-check UI
poetry run venturescope-router-eval  # router calibration dataset
```

## Key project docs

- `docs/c4/README.md` — C4 architecture diagrams and rendering notes. Don't forget to `make c4-render` to see diagrams.
- `src/venturescope/contracts/IMPLEMENTATION.md` — canonical business-document implementation guide
- `docs/adr/` — Architecture Decision Records
- `docs/paywall-manual-smoke.md` — manual smoke checklist for the devnet USDC paywall

If you are changing the business document, profiles, planner flow, or conversation persistence, start with those documents before editing code.
