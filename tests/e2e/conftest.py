"""E2E test fixtures: live Postgres + Streamlit subprocess + Playwright."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E2E_COMPOSE_FILE = PROJECT_ROOT / "infra/compose/docker-compose.e2e.yml"
E2E_DATABASE_URL = "postgresql+psycopg://venture:venture@localhost:5433/venturescope_e2e"
STREAMLIT_PORT = 8799
STREAMLIT_HEALTH_URL = f"http://localhost:{STREAMLIT_PORT}/_stcore/health"
STREAMLIT_BASE_URL = f"http://localhost:{STREAMLIT_PORT}"


def _e2e_env() -> dict[str, str]:
    env = os.environ.copy()
    env["COMPOSE_FILE"] = str(E2E_COMPOSE_FILE)
    env["VENTURESCOPE_DATABASE_URL"] = E2E_DATABASE_URL
    return env


def _run(
    cmd: list[str], *, check: bool = True, timeout: int = 120, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        cmd,
        cwd=PROJECT_ROOT,
        check=check,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def _wait_for_health(url: str, timeout: float = 30.0) -> bool:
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


def _make(
    target: str,
    *,
    check: bool = True,
    timeout: int = 180,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return _run(["make", target], check=check, timeout=timeout, env=env)


@pytest.fixture(scope="session")
def pg_ready() -> Iterator[None]:
    env = _e2e_env()
    _make("db-reset", check=False, env=env)
    _make("db-up", env=env)
    time.sleep(3)
    _make("migrate", env=env)
    yield


@pytest.fixture(scope="session")
def streamlit_server(pg_ready: None) -> Iterator[str]:  # noqa: ARG001
    env = _e2e_env()
    env.setdefault("VENTURESCOPE_ROUTER", "fixed:generic")
    env.setdefault("VENTURESCOPE_FAKE_LLM", "1")
    env.setdefault("VENTURESCOPE_FAKE_ROUTER_CLIENT", "1")
    env["PYTHONUNBUFFERED"] = "1"

    poetry_bin = shutil.which("poetry") or "poetry"
    log_path = PROJECT_ROOT / ".e2e-streamlit.log"
    log_handle = log_path.open("wb")
    proc = subprocess.Popen(  # noqa: S603
        [
            poetry_bin,
            "run",
            "streamlit",
            "run",
            "src/venturescope/app.py",
            "--server.headless=true",
            f"--server.port={STREAMLIT_PORT}",
            "--server.runOnSave=false",
            "--browser.gatherUsageStats=false",
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )

    try:
        if not _wait_for_health(STREAMLIT_HEALTH_URL, timeout=30.0):
            log_handle.flush()
            try:
                out = log_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                out = ""
            proc.terminate()
            proc.wait(timeout=10)
            raise RuntimeError(f"Streamlit failed to become healthy. Output:\n{out}")
        yield STREAMLIT_BASE_URL
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_handle.close()


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args: dict[str, object]) -> dict[str, object]:  # noqa: ARG001
    return {
        "viewport": {"width": 1280, "height": 900},
        "ignore_https_errors": True,
    }


# ---------------------------------------------------------------------------
# Shared conversation seed
# ---------------------------------------------------------------------------

_E2E_DSN = "host=localhost port=5433 dbname=venturescope_e2e user=venture password=venture"


def _build_schema_json() -> str:
    """Return a BusinessDocument JSON string that makes the calculator succeed.

    Mirrors the ``_document()`` fixture in ``test_subscription_recurring_calculator.py``
    and adds the two fields that fixture omits (``launch_horizon_months``,
    ``target_runway_months``) so all 16 ``INPUT_SPECS`` are non-None.
    """
    from venturescope.contracts import (
        AtomicParameter,
        BusinessDocument,
        ParameterComponent,
        ParameterStatus,
        SourceType,
    )
    from venturescope.contracts.parameters import Parameter

    def _p(
        value: float | int,
        *,
        unit: str,
        currency: str | None = None,
        with_component: bool = False,
    ) -> Parameter:  # type: ignore[type-arg]
        p: Parameter = Parameter(  # type: ignore[type-arg]
            value=value,
            unit=unit,
            currency=currency,
            status=ParameterStatus.FOUND,
            source=SourceType.USER,
            source_ref="e2e-seed",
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
    c.opex_salaries_monthly = _p(
        2000.0, unit="money/month", currency="USD", with_component=True
    )
    c.opex_rent_utilities_monthly = _p(500.0, unit="money/month", currency="USD")
    c.opex_marketing_monthly = _p(
        1000.0, unit="money/month", currency="USD", with_component=True
    )
    c.opex_other_monthly = _p(
        200.0, unit="money/month", currency="USD", with_component=True
    )
    c.fixed_serving_cost_monthly = _p(0.0, unit="money/month", currency="USD")
    c.capex_initial = _p(0.0, unit="money", currency="USD", with_component=True)
    c.founding_capital = _p(10_000.0, unit="money", currency="USD")
    c.launch_horizon_months = _p(0, unit="months")
    c.target_runway_months = _p(12, unit="months")
    c.effective_tax_rate = _p(20.0, unit="percent")

    return doc.model_dump_json()


@pytest.fixture()
def seeded_conversation(pg_ready: None) -> str:  # noqa: ARG001
    """Insert a conversation with a user message and full schema snapshot.

    Returns the conversation UUID string.  The Calculator tab only appears when
    ``has_user_messages`` is True, so both a user and an assistant message are
    seeded.  The schema snapshot is attached to the assistant message.
    """
    conv_id = str(uuid.uuid4())
    user_msg_id = str(uuid.uuid4())
    asst_msg_id = str(uuid.uuid4())
    snap_id = str(uuid.uuid4())
    schema_json = _build_schema_json()

    with psycopg.connect(_E2E_DSN) as conn:
        conn.execute(
            "INSERT INTO conversations "
            "  (id, created_at, updated_at, status, detected_profile) "
            "VALUES (%s, now(), now(), 'active', 'generic')",
            (conv_id,),
        )
        conn.execute(
            "INSERT INTO messages "
            "  (id, conversation_id, seq, role, content, created_at) "
            "VALUES (%s, %s, 1, 'user', 'I run a subscription SaaS.', now())",
            (user_msg_id, conv_id),
        )
        conn.execute(
            "INSERT INTO messages "
            "  (id, conversation_id, seq, role, content, created_at) "
            "VALUES (%s, %s, 2, 'assistant', 'Got it. Let me analyse your business.', now())",
            (asst_msg_id, conv_id),
        )
        conn.execute(
            "INSERT INTO schema_snapshots "
            "  (id, conversation_id, message_id, created_at, business_schema) "
            "VALUES (%s, %s, %s, now(), %s::jsonb)",
            (snap_id, conv_id, asst_msg_id, schema_json),
        )
        conn.commit()

    return conv_id
