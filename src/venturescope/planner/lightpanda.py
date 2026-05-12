"""Subprocess wrapper around the lightpanda headless browser binary.

Single source of truth for invoking ``lightpanda``. The planner's search
backend uses this for both SERP fetches and per-result page renders.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from typing import Literal

from .config import get_planner_settings

log = logging.getLogger(__name__)

DumpMode = Literal["html", "markdown", "semantic_tree", "semantic_tree_text"]


class LightpandaError(RuntimeError):
    pass


class LightpandaNotInstalledError(LightpandaError):
    pass


class LightpandaTimeoutError(LightpandaError):
    pass


def fetch(
    url: str,
    *,
    dump: DumpMode = "html",
    strip_mode: str | None = "full",
    wait_until: str | None = None,
    timeout_s: float | None = None,
) -> str:
    """Run ``lightpanda fetch`` against ``url`` and return stdout.

    Raises :class:`LightpandaNotInstalledError` if the binary is missing,
    :class:`LightpandaTimeoutError` on wall-clock timeout, or
    :class:`LightpandaError` on a non-zero exit.
    """
    settings = get_planner_settings()
    binary = settings.lightpanda_bin
    if shutil.which(binary) is None:
        raise LightpandaNotInstalledError(
            f"lightpanda binary {binary!r} not found on PATH; install from "
            "https://github.com/lightpanda-io/browser/releases"
        )

    args: list[str] = [binary, "fetch", "--dump", dump]
    if strip_mode:
        args += ["--strip-mode", strip_mode]
    if wait_until:
        args += ["--wait-until", wait_until]
    args.append(url)

    wall_timeout = timeout_s if timeout_s is not None else settings.search_fetch_timeout_s
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=wall_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise LightpandaTimeoutError(f"lightpanda fetch timed out after {wall_timeout}s") from exc

    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise LightpandaError(f"lightpanda fetch exited {result.returncode}: {stderr[:400]}")
    return result.stdout


__all__ = [
    "DumpMode",
    "LightpandaError",
    "LightpandaNotInstalledError",
    "LightpandaTimeoutError",
    "fetch",
]
