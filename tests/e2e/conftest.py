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
STREAMLIT_PORT = 8799
STREAMLIT_HEALTH_URL = f"http://localhost:{STREAMLIT_PORT}/_stcore/health"
STREAMLIT_BASE_URL = f"http://localhost:{STREAMLIT_PORT}"


def _run(
    cmd: list[str], *, check: bool = True, timeout: int = 120
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        cmd,
        cwd=PROJECT_ROOT,
        check=check,
        capture_output=True,
        text=True,
        timeout=timeout,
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
    target: str, *, check: bool = True, timeout: int = 180
) -> subprocess.CompletedProcess[str]:
    return _run(["make", target], check=check, timeout=timeout)


@pytest.fixture(scope="session")
def pg_ready() -> Iterator[None]:
    _make("db-reset", check=False)
    _make("db-up")
    time.sleep(3)
    _make("migrate")
    yield


@pytest.fixture(scope="session")
def streamlit_server(pg_ready: None) -> Iterator[str]:  # noqa: ARG001
    env = os.environ.copy()
    env["VENTURESCOPE_FAKE_LLM"] = "1"
    env["VENTURESCOPE_ROUTER"] = "fixed:subscription_recurring"

    poetry_bin = shutil.which("poetry") or "poetry"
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
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        if not _wait_for_health(STREAMLIT_HEALTH_URL, timeout=30.0):
            out_bytes = proc.stdout.read() if proc.stdout else b""
            out = out_bytes.decode("utf-8", errors="replace")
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


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args: dict[str, object]) -> dict[str, object]:  # noqa: ARG001
    return {
        "viewport": {"width": 1280, "height": 900},
        "ignore_https_errors": True,
    }
