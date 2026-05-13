from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from loguru import logger as _loguru_logger

from venturescope.config import Settings
from venturescope.observability.logging import (
    _format_callable,
    _state,
    configure_logging,
    get_logger,
)


@pytest.fixture(autouse=True)
def _reset_logging_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    _state["configured"] = False
    yield
    _loguru_logger.remove()
    _state["configured"] = False


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url="postgresql+psycopg://x:y@localhost/db",
        openai_api_key="test",
        openai_model="gpt-test",
        app_log_level="DEBUG",
        log_file_path=str(tmp_path / "logs" / "venturescope.jsonl"),
        log_file_retention="1 day",
        log_file_enabled=True,
    )


def test_format_callable_does_not_raise_on_angle_bracket_record_fields() -> None:
    record = {
        "elapsed": {"repr": "0:00:00", "seconds": 0.0},
        "exception": None,
        "extra": {"lt": "a < b", "gt": "c > d", "both": "<x>"},
        "file": {"name": "<string>", "path": "<string>"},
        "function": "<module>",
        "level": {"name": "INFO", "no": 20, "icon": "i"},
        "line": 1,
        "message": "tags <like> this",
        "module": "<string>",
        "name": "venturescope.smoke",
        "process": {"name": "MainProcess", "id": 1},
        "thread": {"name": "MainThread", "id": 1},
        "time": {"repr": "2026-05-06T20:00:00+00:00", "timestamp": 0.0},
    }

    rendered = _format_callable(record)

    assert "<" not in rendered
    assert ">" not in rendered
    assert r"\u003c" in rendered
    assert r"\u003e" in rendered

    decoded = json.loads(rendered.rstrip("\n").replace("{{", "{").replace("}}", "}"))
    assert decoded["record"]["function"] == "<module>"
    assert decoded["record"]["extra"]["lt"] == "a < b"
    assert decoded["record"]["extra"]["both"] == "<x>"


def test_runtime_emit_with_angle_brackets_produces_pretty_text_without_tag_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(_settings(tmp_path), force=True)
    log = get_logger("venturescope.smoke")

    log.info(
        "smoke <module> message",
        function_hint="<module>",
        compare="a < b > c",
    )
    _loguru_logger.complete()

    captured = capsys.readouterr()
    assert "Tag " not in captured.err
    assert "color directive" not in captured.err

    stderr_lines = [line for line in captured.err.splitlines() if line.strip()]
    assert stderr_lines, "expected at least one stderr line"
    rendered = "\n".join(stderr_lines)
    assert r"smoke \u003cmodule\u003e message" in rendered
    assert r'"function_hint": "\u003cmodule\u003e"' in rendered
    assert r'"compare": "a \u003c b \u003e c"' in rendered

    file_path = tmp_path / "logs" / "venturescope.jsonl"
    assert file_path.exists()
    file_lines = [line for line in file_path.read_text().splitlines() if line.strip()]
    assert file_lines, "expected at least one file line"
    file_last = json.loads(file_lines[-1])
    assert file_last["record"]["message"] == "smoke <module> message"
    assert file_last["record"]["extra"]["compare"] == "a < b > c"


def test_runtime_emit_includes_pretty_multiline_extra_block(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(_settings(tmp_path), force=True)
    log = get_logger("venturescope.smoke")

    log.info("plain message", k="v")
    _loguru_logger.complete()

    err_lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    rendered = "\n".join(err_lines)
    assert "plain message" in rendered
    assert '"k": "v"' in rendered
    assert "\n  {" in rendered


def test_runtime_file_sink_remains_parseable_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(_settings(tmp_path), force=True)
    log = get_logger("venturescope.smoke")

    log.info("json file probe", k="v")
    _loguru_logger.complete()
    _ = capsys.readouterr()

    file_path = tmp_path / "logs" / "venturescope.jsonl"
    file_lines = [line for line in file_path.read_text().splitlines() if line.strip()]
    parsed = json.loads(file_lines[-1])
    assert parsed["record"]["message"] == "json file probe"
    assert parsed["record"]["extra"]["k"] == "v"


def test_runtime_emit_preserves_exception_free_pretty_message_shape(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(_settings(tmp_path), force=True)
    log = get_logger("venturescope.x")

    log.info("ok", k="v")
    _loguru_logger.complete()

    rendered = capsys.readouterr().err
    assert "venturescope.x" in rendered
    assert " - ok" in rendered
    assert '"k": "v"' in rendered


def test_serialize_loguru_record_unchanged_for_safe_inputs() -> None:
    record_dict = {
        "elapsed": {"repr": "0:00:00", "seconds": 0.0},
        "exception": None,
        "extra": {"k": "v"},
        "file": {"name": "x.py", "path": "/x.py"},
        "function": "fn",
        "level": {"name": "INFO", "no": 20, "icon": "i"},
        "line": 1,
        "message": "ok",
        "module": "x",
        "name": "venturescope.x",
        "process": {"name": "MainProcess", "id": 1},
        "thread": {"name": "MainThread", "id": 1},
        "time": {"repr": "2026-05-06T20:00:00+00:00", "timestamp": 0.0},
    }
    from venturescope.observability.logging import serialize_loguru_record

    serialized = serialize_loguru_record(record_dict)
    assert json.loads(serialized)["record"]["message"] == "ok"
    assert "<" not in serialized
    assert ">" not in serialized
