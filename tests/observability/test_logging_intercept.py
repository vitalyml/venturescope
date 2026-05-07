from __future__ import annotations

import importlib
import logging
from pathlib import Path
from types import ModuleType

from venturescope.config import Settings


def _observability_logging() -> ModuleType:
    return importlib.import_module("venturescope.observability.logging")


def test_configure_logging_installs_stdlib_intercept_handler() -> None:
    observability_logging = _observability_logging()

    observability_logging.configure_logging(
        Settings(database_url="sqlite:///:memory:", app_log_level="INFO"),
        force=True,
    )

    root_handlers = logging.getLogger().handlers
    assert root_handlers, "configure_logging should install a stdlib intercept handler"
    assert any(
        handler.__class__.__module__ == "venturescope.observability.logging"
        for handler in root_handlers
    )


def test_stdlib_intercept_preserves_record_metadata(caplog) -> None:
    observability_logging = _observability_logging()
    observability_logging.configure_logging(
        Settings(database_url="sqlite:///:memory:", app_log_level="DEBUG"),
        force=True,
    )

    stdlib_logger = logging.getLogger("venturescope.planner.agent")
    with caplog.at_level(logging.WARNING, logger="venturescope.planner.agent"):
        stdlib_logger.warning(
            "planner structured-output failure: %s -- finishing",
            "invalid-json",
            extra={"target_field": "revenue_streams[0].price_per_unit"},
        )

    record = next(
        record for record in caplog.records if record.name == "venturescope.planner.agent"
    )
    assert record.levelname == "WARNING"
    assert "planner structured-output failure: invalid-json" in record.getMessage()
    assert record.__dict__["target_field"] == "revenue_streams[0].price_per_unit"


def test_alembic_env_has_no_stdlib_logging_setup() -> None:
    env_path = Path(__file__).resolve().parents[2] / "alembic" / "env.py"
    source = env_path.read_text(encoding="utf-8")
    forbidden = (
        "from logging.config import",
        "import logging.config",
        "fileConfig(",
        "logging.getLogger(",
    )
    for needle in forbidden:
        assert needle not in source, (
            f"alembic/env.py must not use stdlib logging setup ({needle!r}); "
            "the observability facade is the single configuration owner"
        )
    assert "import logging" not in source.splitlines()[0:50] or all(
        "import logging" not in line.split("#", 1)[0] for line in source.splitlines()
    ), "alembic/env.py must not import stdlib logging at top level"


def test_configure_logging_does_not_leave_duplicate_stdlib_handlers_for_alembic() -> None:
    observability_logging = _observability_logging()

    root_logger = logging.getLogger()
    sentinel = logging.StreamHandler()
    root_logger.addHandler(sentinel)
    try:
        observability_logging.configure_logging(
            Settings(database_url="sqlite:///:memory:", app_log_level="INFO"),
            force=True,
        )

        intercept_handlers = [
            h
            for h in root_logger.handlers
            if h.__class__.__module__ == "venturescope.observability.logging"
        ]
        assert len(intercept_handlers) == 1, (
            "configure_logging(force=True) must install exactly one "
            f"InterceptHandler, found {len(intercept_handlers)}"
        )

        alembic_logger = logging.getLogger("alembic.runtime.migration")
        assert alembic_logger.getEffectiveLevel() >= logging.WARNING, (
            "third-party alembic loggers must be floored at WARNING by the facade"
        )
    finally:
        if sentinel in root_logger.handlers:
            root_logger.removeHandler(sentinel)
