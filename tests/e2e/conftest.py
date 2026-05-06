"""E2E test fixtures: live Postgres + Streamlit subprocess + Playwright."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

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
