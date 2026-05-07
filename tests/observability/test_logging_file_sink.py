from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

from venturescope.config import Settings


def _observability_logging() -> ModuleType:
    return importlib.import_module("venturescope.observability.logging")


@dataclass(frozen=True)
class LoguruAddCall:
    args: tuple[object, ...]
    kwargs: dict[str, object]


@dataclass(frozen=True)
class MkdirCall:
    path: str
    args: tuple[object, ...]
    kwargs: dict[str, object]


def test_configure_logging_adds_json_file_sink_with_operational_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observability_logging = _observability_logging()
    add_calls: list[LoguruAddCall] = []
    mkdir_calls: list[MkdirCall] = []

    def fake_add(*args: object, **kwargs: object) -> int:
        add_calls.append(LoguruAddCall(args=args, kwargs=kwargs))
        return len(add_calls)

    def fake_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        mkdir_calls.append(MkdirCall(path=str(self), args=args, kwargs=kwargs))

    monkeypatch.setattr("loguru.logger.add", fake_add)
    monkeypatch.setattr("loguru.logger.remove", lambda *args, **kwargs: None)
    monkeypatch.setattr(Path, "mkdir", fake_mkdir)

    observability_logging.configure_logging(
        Settings(database_url="sqlite:///:memory:", app_log_level="INFO"),
        force=True,
    )

    file_sink_calls = [
        call
        for call in add_calls
        if call.args and isinstance(call.args[0], str) and call.args[0].endswith(".jsonl")
    ]
    assert file_sink_calls, "configure_logging should configure an on-disk JSON log sink"
    assert any(call.args[0] == "logs/venturescope.jsonl" for call in file_sink_calls)
    assert any(call.kwargs.get("rotation") == "00:00" for call in file_sink_calls)
    assert any(call.kwargs.get("retention") == "14 days" for call in file_sink_calls)
    assert any(call.kwargs.get("enqueue") is True for call in file_sink_calls)
    assert any(
        call.kwargs.get("serialize") is not True and callable(call.kwargs.get("format"))
        for call in file_sink_calls
    )
    assert any(
        call.path == "logs" and call.kwargs == {"parents": True, "exist_ok": True}
        for call in mkdir_calls
    )


def test_configure_logging_registers_logger_complete_for_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observability_logging = _observability_logging()
    registered: list[Callable[[], object]] = []
    completed: list[bool] = []

    def fake_complete() -> None:
        completed.append(True)

    monkeypatch.setattr("loguru.logger.add", lambda *args, **kwargs: 1)
    monkeypatch.setattr("loguru.logger.remove", lambda *args, **kwargs: None)
    monkeypatch.setattr("loguru.logger.complete", fake_complete)

    def fake_register(func: Callable[[], object]) -> None:
        registered.append(func)

    monkeypatch.setattr("atexit.register", fake_register)

    observability_logging.configure_logging(
        Settings(database_url="sqlite:///:memory:", app_log_level="INFO"),
        force=True,
    )

    assert registered, "configure_logging should register an atexit sink completion hook"
    registered[-1]()
    assert completed == [True]
