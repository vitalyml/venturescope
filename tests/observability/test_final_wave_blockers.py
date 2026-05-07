"""Regression tests pinning the four final-wave reviewer blockers.

Each test exercises ONE reviewer-cited contract so future regressions are
caught at the exact symptom the reviewers reported.
"""

from __future__ import annotations

import importlib
import io
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest
from loguru import logger as _loguru_logger

from venturescope.config import Settings


def _observability_logging() -> ModuleType:
    return importlib.import_module("venturescope.observability.logging")


@dataclass(frozen=True)
class _AddCall:
    args: tuple[object, ...]
    kwargs: dict[str, object]


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    obs = _observability_logging()
    obs._state["configured"] = False
    yield
    _loguru_logger.remove()
    obs._state["configured"] = False


def test_default_sink_count_is_two_when_file_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan: exactly two default sinks (console + file) when file logging enabled.

    Reviewer F-wave finding: the prior implementation registered a third
    Loguru-to-stdlib propagation sink globally, violating the sink-count
    contract. The propagation bridge now lives only in the test fixture.
    """
    obs = _observability_logging()
    add_calls: list[_AddCall] = []

    def fake_add(*args: object, **kwargs: object) -> int:
        add_calls.append(_AddCall(args=args, kwargs=kwargs))
        return len(add_calls)

    monkeypatch.setattr("loguru.logger.add", fake_add)
    monkeypatch.setattr("loguru.logger.remove", lambda *args, **kwargs: None)

    obs.configure_logging(
        Settings(database_url="sqlite:///:memory:", app_log_level="INFO"),
        force=True,
    )

    assert len(add_calls) == 2, (
        f"configure_logging must register exactly 2 sinks when file enabled "
        f"(console + file); got {len(add_calls)}"
    )


def test_default_sink_count_is_one_when_file_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan: exactly one default sink (console only) when file logging disabled."""
    obs = _observability_logging()
    add_calls: list[_AddCall] = []

    def fake_add(*args: object, **kwargs: object) -> int:
        add_calls.append(_AddCall(args=args, kwargs=kwargs))
        return len(add_calls)

    monkeypatch.setattr("loguru.logger.add", fake_add)
    monkeypatch.setattr("loguru.logger.remove", lambda *args, **kwargs: None)

    obs.configure_logging(
        Settings(
            database_url="sqlite:///:memory:",
            app_log_level="INFO",
            log_file_enabled=False,
        ),
        force=True,
    )

    assert len(add_calls) == 1, (
        f"configure_logging must register exactly 1 sink when file disabled "
        f"(console only); got {len(add_calls)}"
    )


def test_repeated_force_setup_does_not_grow_sink_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Idempotency: 5x force-setup must not multiply sinks beyond plan limits."""
    obs = _observability_logging()
    add_calls: list[_AddCall] = []
    remove_calls: list[int] = [0]

    def fake_add(*args: object, **kwargs: object) -> int:
        add_calls.append(_AddCall(args=args, kwargs=kwargs))
        return len(add_calls)

    def fake_remove(*args: object, **kwargs: object) -> None:
        remove_calls[0] += 1
        add_calls.clear()

    monkeypatch.setattr("loguru.logger.add", fake_add)
    monkeypatch.setattr("loguru.logger.remove", fake_remove)

    settings = Settings(database_url="sqlite:///:memory:", app_log_level="INFO")
    for _ in range(5):
        obs.configure_logging(settings, force=True)

    assert len(add_calls) == 2, (
        f"After 5x force-setup, sinks must still equal 2 (console+file); got {len(add_calls)}"
    )


def test_serialized_exception_envelope_matches_loguru_serialize_true_shape() -> None:
    """Exception envelope must match Loguru ``serialize=True`` (boolean traceback).

    Reviewer F-wave finding: the prior implementation emitted ``traceback`` as
    a formatted string. Loguru's ``serialize=True`` emits ``traceback: true``
    (a boolean indicating presence) — the schema-equivalence contract the
    plan requires.
    """
    obs = _observability_logging()

    sink = io.StringIO()
    sink_id = _loguru_logger.add(sink, serialize=True, level="ERROR")
    try:
        try:
            raise ValueError("regression probe")
        except ValueError:
            _loguru_logger.exception("schema probe")
    finally:
        _loguru_logger.remove(sink_id)

    baseline = json.loads(sink.getvalue().strip().splitlines()[-1])
    custom = json.loads(obs.serialize_loguru_record(baseline["record"]))

    baseline_exc = baseline["record"]["exception"]
    custom_exc = custom["record"]["exception"]

    assert isinstance(baseline_exc, dict), "Loguru baseline must produce a dict exception envelope"
    assert isinstance(custom_exc, dict)
    assert set(custom_exc.keys()) == set(baseline_exc.keys()) == {"type", "value", "traceback"}
    assert custom_exc["type"] == baseline_exc["type"] == "ValueError"
    assert custom_exc["value"] == baseline_exc["value"] == "regression probe"
    assert isinstance(custom_exc["traceback"], bool), (
        f"traceback must be a bool to match Loguru serialize=True shape; "
        f"got {type(custom_exc['traceback']).__name__}"
    )
    assert custom_exc["traceback"] is True
    assert custom_exc["traceback"] == baseline_exc["traceback"]


def test_serialized_exception_is_none_when_no_exception() -> None:
    """No-exception case must match Loguru's ``None`` envelope."""
    obs = _observability_logging()

    sink = io.StringIO()
    sink_id = _loguru_logger.add(sink, serialize=True, level="INFO")
    try:
        _loguru_logger.info("no-exc probe")
    finally:
        _loguru_logger.remove(sink_id)

    baseline = json.loads(sink.getvalue().strip().splitlines()[-1])
    custom = json.loads(obs.serialize_loguru_record(baseline["record"]))

    assert baseline["record"]["exception"] is None
    assert custom["record"]["exception"] is None


def test_file_sink_init_failure_wraps_arbitrary_exception_class_in_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """File sink fail-fast must wrap ANY exception class, not just OSError/ValueError.

    Reviewer F-wave finding: the prior implementation only caught
    ``(OSError, ValueError)``. Loguru can raise arbitrary exception classes
    during sink construction; the plan's Must-Have contract requires
    fail-fast wrapping with the path and original error class for any failure.
    """
    obs = _observability_logging()

    class CustomLoguruInitError(RuntimeError):
        pass

    real_add = _loguru_logger.add
    call_count = [0]

    def fake_add(*args: object, **kwargs: object) -> int:
        call_count[0] += 1
        if call_count[0] == 2:
            raise CustomLoguruInitError("simulated loguru-internal failure")
        return real_add(*args, **kwargs)

    monkeypatch.setattr("loguru.logger.add", fake_add)

    with pytest.raises(RuntimeError) as excinfo:
        obs.configure_logging(
            Settings(database_url="sqlite:///:memory:", app_log_level="INFO"),
            force=True,
        )

    msg = str(excinfo.value)
    assert "Failed to initialize log file sink" in msg
    assert "logs/venturescope.jsonl" in msg
    assert "CustomLoguruInitError" in msg, (
        "RuntimeError must name the original exception class so operators can diagnose the failure"
    )
    assert isinstance(excinfo.value.__cause__, CustomLoguruInitError)


def test_stdlib_intercept_preserves_original_caller_metadata_in_loguru_record(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Intercepted stdlib records must carry the original caller's file/function/line.

    Reviewer F-wave finding: serialized JSON for stdlib-intercepted records
    pointed at ``observability.logging:emit`` instead of the actual stdlib
    caller. Root cause: the frame walk only skipped ``logging.__file__`` and
    not this module's own file, so depth landed on ``InterceptHandler.emit``.
    """
    obs = _observability_logging()
    obs.configure_logging(
        Settings(
            database_url="sqlite:///:memory:",
            app_log_level="DEBUG",
            log_file_enabled=False,
        ),
        force=True,
    )

    captured = io.StringIO()
    sink_id = _loguru_logger.add(captured, level="DEBUG", format=obs._format_callable)
    try:
        stdlib_logger = logging.getLogger("venturescope.test.intercept_caller_metadata")
        stdlib_logger.warning("stdlib caller metadata probe")
        _loguru_logger.complete()
    finally:
        _loguru_logger.remove(sink_id)

    lines = [line for line in captured.getvalue().splitlines() if line.strip()]
    assert lines, "expected at least one captured Loguru record"

    record = json.loads(lines[-1])["record"]

    facade_path = os.path.normcase(os.path.abspath(_observability_logging().__file__ or ""))
    record_file_path = os.path.normcase(os.path.abspath(record["file"]["path"]))

    assert record["function"] != "emit", (
        f"Loguru record function must NOT be InterceptHandler.emit; "
        f"got function={record['function']!r}, file={record['file']['path']!r}"
    )
    assert record_file_path != facade_path, (
        f"Loguru record file must NOT be the facade module; got {record['file']['path']!r}"
    )
    assert record["name"] == "venturescope.test.intercept_caller_metadata"
    assert record["message"] == "stdlib caller metadata probe"
