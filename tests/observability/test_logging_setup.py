from __future__ import annotations

import importlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

from venturescope.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LoguruAddCall:
    args: tuple[object, ...]
    kwargs: dict[str, object]


def _observability_logging() -> ModuleType:
    return importlib.import_module("venturescope.observability.logging")


def test_required_public_logging_facade_shape() -> None:
    observability_logging = _observability_logging()

    configure_signature = inspect.signature(observability_logging.configure_logging)
    assert list(configure_signature.parameters) == ["settings", "force"]
    assert configure_signature.parameters["settings"].default is None
    assert configure_signature.parameters["force"].kind is inspect.Parameter.KEYWORD_ONLY
    assert configure_signature.parameters["force"].default is False
    assert configure_signature.return_annotation in {None, "None"}

    get_logger_signature = inspect.signature(observability_logging.get_logger)
    assert list(get_logger_signature.parameters) == ["name"]


def test_settings_include_required_logging_defaults_without_privacy_toggles() -> None:
    fields = Settings.model_fields
    required_defaults = {
        "app_log_level": "INFO",
        "log_file_path": "logs/venturescope.jsonl",
        "log_file_retention": "14 days",
        "log_file_enabled": True,
    }

    for name, default in required_defaults.items():
        assert name in fields
        assert fields[name].default == default

    forbidden_settings = {
        "no_logging_privacy",
        "unsafe_compat",
        "app_env",
        "log_format",
        "log_diagnose",
    }
    assert forbidden_settings.isdisjoint(Settings.model_fields)


def test_forbidden_logging_env_toggles_are_not_documented_or_parsed() -> None:
    config_source = (PROJECT_ROOT / "src/venturescope/config.py").read_text(encoding="utf-8")
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    combined = f"{config_source}\n{env_example}"

    forbidden_env = {
        "VENTURESCOPE_NO_LOGGING_PRIVACY",
        "VENTURESCOPE_UNSAFE_COMPAT",
        "VENTURESCOPE_APP_ENV",
        "VENTURESCOPE_LOG_FORMAT",
        "VENTURESCOPE_LOG_DIAGNOSE",
    }
    for name in forbidden_env:
        assert name not in combined


def test_configure_logging_uses_settings_log_level_and_required_json_sink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observability_logging = _observability_logging()
    add_calls: list[LoguruAddCall] = []

    def fake_add(*args: object, **kwargs: object) -> int:
        add_calls.append(LoguruAddCall(args=args, kwargs=kwargs))
        return len(add_calls)

    monkeypatch.setattr("loguru.logger.add", fake_add)
    monkeypatch.setattr("loguru.logger.remove", lambda *args, **kwargs: None)

    assert (
        observability_logging.configure_logging(
            Settings(database_url="sqlite:///:memory:", app_log_level="WARNING"),
            force=True,
        )
        is None
    )

    assert add_calls, "configure_logging should add at least one Loguru sink"
    assert any(call.kwargs.get("level") == "WARNING" for call in add_calls)
    assert any(
        call.kwargs.get("serialize") is not True and callable(call.kwargs.get("format"))
        for call in add_calls
    )


def test_configured_console_and_file_sinks_emit_parseable_json_lines(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observability_logging = _observability_logging()
    monkeypatch.chdir(tmp_path)

    observability_logging.configure_logging(
        Settings(database_url="sqlite:///:memory:", app_log_level="INFO"),
        force=True,
    )
    app_logger = observability_logging.get_logger("venturescope.observability.json_output")
    app_logger.bind(conversation_id="conv-json", sink_probe="console-file").info("json sink probe")

    from loguru import logger as loguru_logger

    _ = loguru_logger.complete()
    captured = capsys.readouterr()
    console_lines = [line for line in f"{captured.err}\n{captured.out}".splitlines() if line]
    assert console_lines, "configure_logging should emit JSON records to a console sink"

    console_payload = json.loads(console_lines[-1])
    assert set(console_payload) == {"text", "record"}
    assert console_payload["record"]["message"] == "json sink probe"
    assert console_payload["record"]["extra"]["conversation_id"] == "conv-json"

    log_path = tmp_path / "logs/venturescope.jsonl"
    assert log_path.exists()
    file_payload = json.loads(log_path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert set(file_payload) == {"text", "record"}
    assert file_payload["record"]["message"] == "json sink probe"
    assert file_payload["record"]["extra"]["sink_probe"] == "console-file"
