"""Live paywall demo — scan the QR with Phantom to pay.

Seeds a conversation, starts Streamlit with VENTURESCOPE_SOLANA_REAL=1,
opens a headed browser at the payment modal, then pauses so you can scan
the QR with your devnet wallet and watch the charts unlock.

Usage:
    VENTURESCOPE_MERCHANT_PUBKEY=... VENTURESCOPE_SOLANA_RPC_URL=... \\
        poetry run python scripts/demo_paywall_live.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import psycopg
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PORT = 8800
BASE_URL = f"http://localhost:{PORT}"
HEALTH_URL = f"{BASE_URL}/_stcore/health"
DSN = "host=localhost port=5433 dbname=venturescope_e2e user=venture password=venture"
E2E_DATABASE_URL = "postgresql+psycopg://venture:venture@localhost:5433/venturescope_e2e"


def _build_schema_json() -> str:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from venturescope.contracts import (
        AtomicParameter,
        BusinessDocument,
        ParameterComponent,
        ParameterStatus,
        SourceType,
    )
    from venturescope.contracts.parameters import Parameter

    def _p(  # type: ignore[type-arg]
        value: float | int, *, unit: str, currency: str | None = None, with_component: bool = False
    ) -> Parameter:
        p: Parameter = Parameter(  # type: ignore[type-arg]
            value=value,
            unit=unit,
            currency=currency,
            status=ParameterStatus.FOUND,
            source=SourceType.USER,
            source_ref="demo-seed",
            confidence="high",
        )
        if with_component:
            p.components = [
                ParameterComponent(
                    key="line_item",
                    value=AtomicParameter(  # type: ignore[type-arg]
                        value=value,
                        unit=unit,
                        currency=currency,
                        source=SourceType.USER,
                        confidence="high",
                    ),
                )
            ]
        return p

    doc = BusinessDocument.empty()
    rs = doc.revenue_streams[0]
    rs.price_per_unit = _p(50.0, unit="money/month", currency="USD")
    rs.units_per_month_initial = _p(100.0, unit="subscribers")
    rs.organic_new_subscribers_per_month = _p(10.0, unit="subscribers/month")
    rs.variable_cost_per_unit = _p(
        10.0, unit="money/subscriber", currency="USD", with_component=True
    )
    cd = doc.customer_dynamics
    assert cd is not None
    cd.acquisition_cost_per_customer = _p(100.0, unit="money/subscriber", currency="USD")
    cd.monthly_churn_rate = _p(5.0, unit="percent")
    c = doc.core
    c.opex_salaries_monthly = _p(2000.0, unit="money/month", currency="USD", with_component=True)
    c.opex_rent_utilities_monthly = _p(500.0, unit="money/month", currency="USD")
    c.opex_marketing_monthly = _p(1000.0, unit="money/month", currency="USD", with_component=True)
    c.opex_other_monthly = _p(200.0, unit="money/month", currency="USD", with_component=True)
    c.fixed_serving_cost_monthly = _p(0.0, unit="money/month", currency="USD")
    c.capex_initial = _p(0.0, unit="money", currency="USD", with_component=True)
    c.founding_capital = _p(10_000.0, unit="money", currency="USD")
    c.launch_horizon_months = _p(0, unit="months")
    c.target_runway_months = _p(12, unit="months")
    c.effective_tax_rate = _p(20.0, unit="percent")
    return doc.model_dump_json()


def seed_conversation() -> str:
    conv_id = str(uuid.uuid4())
    user_msg_id = str(uuid.uuid4())
    asst_msg_id = str(uuid.uuid4())
    snap_id = str(uuid.uuid4())
    schema_json = _build_schema_json()
    with psycopg.connect(DSN) as conn:
        conn.execute(
            "INSERT INTO conversations (id, created_at, updated_at, status, detected_profile) "
            "VALUES (%s, now(), now(), 'active', 'generic')",
            (conv_id,),
        )
        conn.execute(
            "INSERT INTO messages (id, conversation_id, seq, role, content, created_at) "
            "VALUES (%s, %s, 1, 'user', 'I run a subscription SaaS.', now())",
            (user_msg_id, conv_id),
        )
        conn.execute(
            "INSERT INTO messages (id, conversation_id, seq, role, content, created_at) "
            "VALUES (%s, %s, 2, 'assistant', 'Got it.', now())",
            (asst_msg_id, conv_id),
        )
        conn.execute(
            "INSERT INTO schema_snapshots"
            " (id, conversation_id, message_id, created_at, business_schema)"
            " VALUES (%s, %s, %s, now(), %s::jsonb)",
            (snap_id, conv_id, asst_msg_id, schema_json),
        )
        conn.commit()
    return conv_id


def wait_for_health(url: str, timeout: float = 40.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:  # noqa: S310
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.5)
    return False


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--conv", help="Reuse an existing conversation UUID instead of seeding a new one"
    )
    args = parser.parse_args()

    for var in ("VENTURESCOPE_MERCHANT_PUBKEY", "VENTURESCOPE_SOLANA_RPC_URL"):
        if not os.environ.get(var):
            sys.exit(f"Missing env var: {var}")

    if args.conv:
        conv_id = args.conv
        print(f"Reusing conversation: {conv_id}")
    else:
        print("Seeding conversation …")
        conv_id = seed_conversation()
        print(f"Conversation: {conv_id}")

    env = os.environ.copy()
    env["VENTURESCOPE_DATABASE_URL"] = E2E_DATABASE_URL
    env["VENTURESCOPE_SOLANA_REAL"] = "1"
    env["VENTURESCOPE_ROUTER"] = "fixed:generic"
    env["VENTURESCOPE_FAKE_LLM"] = "1"
    env["VENTURESCOPE_FAKE_ROUTER_CLIENT"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    poetry_bin = shutil.which("poetry") or str(Path.home() / ".local/bin/poetry")
    log_path = PROJECT_ROOT / ".demo-paywall.log"
    log_handle = log_path.open("wb")

    print(f"Starting Streamlit on port {PORT} …")
    proc = subprocess.Popen(  # noqa: S603
        [
            poetry_bin,
            "run",
            "streamlit",
            "run",
            "src/venturescope/app.py",
            "--server.headless=true",
            f"--server.port={PORT}",
            "--server.runOnSave=false",
            "--browser.gatherUsageStats=false",
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )

    try:
        if not wait_for_health(HEALTH_URL):
            proc.terminate()
            sys.exit(f"Streamlit failed to start — check {log_path}")
        print("Streamlit ready.\n")

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=False, slow_mo=500)
            ctx = browser.new_context(viewport={"width": 1280, "height": 900})
            page = ctx.new_page()

            page.goto(f"{BASE_URL}/?conv={conv_id}")
            page.locator("[data-testid='history-loaded']").first.wait_for(
                state="attached", timeout=15_000
            )

            page.get_by_role("tab", name="Calculator").click()
            mrr_tab = page.get_by_role("tab", name="MRR")
            mrr_tab.wait_for(state="visible", timeout=15_000)
            mrr_tab.click()
            page.get_by_text("🔒 MRR is locked").first.wait_for(state="visible", timeout=15_000)

            page.get_by_role("button", name="Unlock with USDC").first.click()
            page.get_by_text("USDC on Solana Devnet", exact=False).first.wait_for(
                state="visible", timeout=12_000
            )

            print("=" * 60)
            print("Payment modal is open. Scan the QR with Phantom (devnet).")
            print("After approving, wait ~5-10s — modal closes automatically.")
            print("Do NOT touch the Playwright inspector.")
            print("=" * 60)

            page.pause()
            browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        log_handle.close()


if __name__ == "__main__":
    main()
