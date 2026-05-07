from __future__ import annotations

import importlib
from collections.abc import Iterator
from types import ModuleType
from typing import Protocol

import pytest
from loguru import logger as _loguru_logger

from venturescope.config import Settings


def _observability_logging() -> ModuleType:
    return importlib.import_module("venturescope.observability.logging")


class LoguruCaplogBridge(Protocol):
    def __call__(self, settings: Settings, *, logger_name: str) -> object: ...


@pytest.fixture
def loguru_caplog_bridge() -> Iterator[LoguruCaplogBridge]:
    """Configure the plan-required facade so Loguru records are visible to caplog.

    The Loguru-to-stdlib propagation sink is **not** installed by
    ``configure_logging`` (sink-count contract: console + optional file only).
    This fixture installs that sink locally for the duration of the test and
    removes it on teardown, so caplog can observe Loguru-origin records
    without violating the production sink-count invariant.
    """
    installed_sink_ids: list[int] = []

    def _bridge(settings: Settings, *, logger_name: str) -> object:
        observability_logging = _observability_logging()
        observability_logging.configure_logging(settings, force=True)
        sink_id = _loguru_logger.add(
            observability_logging._stdlib_propagation_sink,
            level=settings.app_log_level,
            format="{message}",
        )
        installed_sink_ids.append(sink_id)
        return observability_logging.get_logger(logger_name)

    yield _bridge

    for sink_id in installed_sink_ids:
        try:
            _loguru_logger.remove(sink_id)
        except ValueError:
            pass
