"""Loguru-based logging facade for VentureScope.

This module is the single configuration owner for first-party logging. It exposes:

* ``configure_logging`` - idempotent, explicit setup that wires a pretty-text
  console sink, an optional daily-rotated pretty-text file sink, and a stdlib
  intercept handler.
* ``get_logger`` - returns a Loguru logger whose records carry the given module name.
* ``serialize_loguru_record`` - custom serializer that remains schema-equivalent
  to Loguru's ``serialize=True`` envelope for compatibility and tests.
* ``InterceptHandler`` - stdlib ``logging.Handler`` that routes stdlib records into
  Loguru using the official Loguru migration pattern.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger as _loguru_logger

from venturescope.config import Settings, get_settings

__all__ = [
    "InterceptHandler",
    "configure_logging",
    "get_logger",
    "serialize_loguru_record",
]


# Third-party loggers are floored at WARNING so application logs remain readable.
_THIRD_PARTY_LOGGERS: tuple[str, ...] = (
    "sqlalchemy.engine",
    "httpx",
    "langchain",
    "langgraph",
    "openai",
    "alembic",
)


# Stdlib ``LogRecord`` attributes that must not be passed back through ``extra``
# when re-emitting a record, because they conflict with the public LogRecord API.
_STDLIB_RESERVED_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


# Internal facade state. Configuration is performed exactly once unless ``force``
# is set; ``_propagating`` guards against intercept/propagation feedback loops.
_state: dict[str, bool] = {"configured": False}
_propagating = threading.local()

# Absolute path of this module. Used by InterceptHandler.emit to skip its own
# frames during depth calculation, so the Loguru record points at the original
# stdlib caller rather than at this file.
_THIS_FILE: str = os.path.normcase(os.path.abspath(__file__))
_LOGGING_FILE: str = os.path.normcase(os.path.abspath(logging.__file__))


class InterceptHandler(logging.Handler):
    """Stdlib handler that forwards records into Loguru.

    Implements the official Loguru migration pattern documented in the Loguru
    README. Skips records that originated from our Loguru-to-stdlib propagation
    sink so the two directions cannot loop into each other.
    """

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - thin glue
        if getattr(_propagating, "active", False):
            return

        try:
            level: str | int = _loguru_logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Walk the stack until we leave both the stdlib logging module AND this
        # InterceptHandler module, so the Loguru record's file/function/line
        # reflect the original caller rather than this handler. Skipping only
        # ``logging.__file__`` (Loguru's documented recipe) is insufficient
        # because ``emit`` itself lives in this module, not in stdlib logging.
        frame: Any = sys._getframe(0)
        depth = 0
        while frame is not None:
            filename = os.path.normcase(os.path.abspath(frame.f_code.co_filename))
            if filename != _LOGGING_FILE and filename != _THIS_FILE:
                break
            frame = frame.f_back
            depth += 1

        extra = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STDLIB_RESERVED_ATTRS and not key.startswith("_")
        }

        bound = _loguru_logger
        if extra:
            bound = bound.bind(**extra)
        bound = bound.opt(depth=depth, exception=record.exc_info)

        logger_name = record.name
        bound.patch(lambda r: r.update(name=logger_name)).log(  # type: ignore[call-arg]
            level, record.getMessage()
        )


# ---------------------------------------------------------------------------
# Custom serializer (schema-equivalent to Loguru ``serialize=True``)
# ---------------------------------------------------------------------------


def _serialize_time(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {"repr": str(value), "timestamp": value.timestamp()}


def _serialize_level(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {"name": value.name, "no": value.no, "icon": value.icon}


def _serialize_file(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {"name": value.name, "path": value.path}


def _serialize_process(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {"name": value.name, "id": value.id}


def _serialize_thread(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {"name": value.name, "id": value.id}


def _serialize_elapsed(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {"repr": str(value), "seconds": value.total_seconds()}


def _serialize_exception(value: Any) -> Any:
    """Match Loguru ``serialize=True`` exception envelope.

    Loguru emits ``None`` when no exception is attached and
    ``{"type": <name>, "value": <str>, "traceback": <bool>}`` otherwise, where
    ``traceback`` is a boolean indicating whether a traceback object was
    captured (not the formatted traceback string). Schema-equivalence is the
    contract; the formatted traceback string is intentionally excluded.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        return value

    exc_type = value.type
    exc_value = value.value
    exc_tb = value.traceback
    return {
        "type": exc_type.__name__ if exc_type is not None else None,
        "value": str(exc_value) if exc_value is not None else None,
        "traceback": exc_tb is not None,
    }


def _record_to_dict(record: Any) -> dict[str, Any]:
    extra = record.get("extra", {}) if hasattr(record, "get") else record["extra"]
    has_get = hasattr(record, "get")
    exception_value = record.get("exception") if has_get else record["exception"]
    return {
        "elapsed": _serialize_elapsed(record["elapsed"]),
        "exception": _serialize_exception(exception_value),
        "extra": {k: v for k, v in dict(extra).items() if k != "serialized"},
        "file": _serialize_file(record["file"]),
        "function": record["function"],
        "level": _serialize_level(record["level"]),
        "line": record["line"],
        "message": record["message"],
        "module": record["module"],
        "name": record["name"],
        "process": _serialize_process(record["process"]),
        "thread": _serialize_thread(record["thread"]),
        "time": _serialize_time(record["time"]),
    }


def _format_text(record_dict: dict[str, Any]) -> str:
    """Reproduce Loguru's default ``serialize=True`` ``text`` field.

    Loguru's default format is::

        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
        "{name}:{function}:{line} - {message}"

    plus a trailing newline. We rebuild it from the serialized record dict so
    the function works for both live records (sink format callable) and already
    serialized dicts (test inputs).
    """
    time_repr = record_dict["time"]["repr"]
    try:
        parsed = datetime.fromisoformat(time_repr)
    except ValueError:
        parsed = None

    if parsed is not None:
        formatted_time = parsed.strftime("%Y-%m-%d %H:%M:%S") + f".{parsed.microsecond // 1000:03d}"
    else:
        formatted_time = time_repr

    level_name = record_dict["level"]["name"]
    return (
        f"{formatted_time} | {level_name:<8} | "
        f"{record_dict['name']}:{record_dict['function']}:"
        f"{record_dict['line']} - {record_dict['message']}\n"
    )


def _pretty_extra_dict(record: Any) -> dict[str, Any]:
    extra = record.get("extra", {}) if hasattr(record, "get") else record["extra"]
    return {k: v for k, v in dict(extra).items() if k not in {"serialized", "pretty_extra"}}


def _format_pretty_extra(record: Any) -> str:
    extra = _pretty_extra_dict(record)
    if not extra:
        return ""
    payload = json.dumps(extra, default=str, ensure_ascii=False, indent=2)
    indented = "\n".join(f"  {line}" for line in payload.splitlines())
    return f"\n{indented}"


def _escape_loguru_format_literal(payload: str) -> str:
    """Escape a rendered payload so Loguru treats it as literal text."""
    payload = payload.replace("{", "{{").replace("}", "}}")
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e")
    return payload


def serialize_loguru_record(record: Any) -> str:
    """Serialize a Loguru record (live or dict-shape) to a JSON envelope.

    Output is schema-equivalent to Loguru's ``serialize=True``: a top-level
    object with ``text`` (formatted line) and ``record`` (record fields).
    """
    record_dict = _record_to_dict(record)
    text = _format_text(record_dict)
    payload = {"text": text, "record": record_dict}
    return json.dumps(payload, default=str, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Sink wiring
# ---------------------------------------------------------------------------


def _format_callable(record: Any) -> str:
    """Return the serialized JSON line as a Loguru-safe format pattern.

    Loguru applies two transformations to the string returned by a format
    callable that we must defuse:

    1. ``str.format`` substitution requires literal ``{`` and ``}`` to be
       doubled, otherwise JSON braces are interpreted as field placeholders.
    2. ``Colorizer.prepare_format`` parses ``<tag>...</tag>`` markup
       unconditionally (even when ``colorize=False``) and raises on unknown
       tags such as ``<module>`` that appear in serialized record fields.
       Loguru's documented ``\\<`` escape is brittle: the backslash is only
       consumed when the following text actually parses as a tag name, so
       sequences like ``c \\< d`` leak the backslash into output.

    Solution: replace every ``<`` and ``>`` in the JSON envelope with their
    JSON Unicode escape forms (``\\u003c`` / ``\\u003e``). The Loguru format
    string then contains no angle brackets at all, so the tag parser is a
    no-op. Downstream readers see literal ``\\u003c``/``\\u003e`` characters
    in the output, which are valid JSON escape sequences that ``json.loads``
    decodes back to ``<``/``>``. The parsed JSON is therefore semantically
    equivalent to ``serialize_loguru_record(record)``.
    """
    payload = serialize_loguru_record(record)
    return _escape_loguru_format_literal(payload) + "\n"


def _pretty_format_callable(record: Any) -> str:
    record_dict = _record_to_dict(record)
    payload = _format_text(record_dict).rstrip("\n") + _format_pretty_extra(record) + "\n"
    return _escape_loguru_format_literal(payload)


def _stdlib_propagation_sink(message: Any) -> None:
    """Bridge Loguru records to stdlib logging so pytest ``caplog`` sees them.

    This sink is **not** installed by ``configure_logging`` because the plan
    mandates exactly two default sinks (console + optional file). Test code
    that needs caplog visibility installs and removes this sink locally via
    the ``loguru_caplog_bridge`` fixture in ``tests/conftest.py``.
    """
    record = message.record
    py_logger = logging.getLogger(record["name"])
    level_no = record["level"].no
    if not py_logger.isEnabledFor(level_no):
        return

    extra = {
        key: value
        for key, value in dict(record["extra"]).items()
        if key != "serialized" and key not in _STDLIB_RESERVED_ATTRS
    }

    _propagating.active = True
    try:
        py_logger.log(level_no, record["message"], extra=extra)
    finally:
        _propagating.active = False


def configure_logging(settings: Settings | None = None, *, force: bool = False) -> None:
    """Configure Loguru sinks and stdlib intercept once.

    Idempotent: subsequent calls are no-ops unless ``force=True``. When forced,
    existing Loguru sinks and our intercept handler are removed before the new
    sinks are installed, so handler counts stay stable across repeated setup.
    """
    if _state["configured"] and not force:
        return

    if settings is None:
        settings = get_settings()

    level = settings.app_log_level

    _loguru_logger.remove()

    # Console sink (pretty text with structured extras on follow-up lines).
    _loguru_logger.add(
        sys.stderr,
        level=level,
        format=_pretty_format_callable,
        backtrace=False,
        diagnose=False,
        catch=True,
    )

    # File sink (JSON via custom serializer, daily rotation, retention).
    if settings.log_file_enabled:
        log_path = Path(settings.log_file_path)
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"Failed to prepare log directory {log_path.parent!s}: {type(exc).__name__}: {exc}"
            ) from exc
        try:
            _loguru_logger.add(
                str(log_path),
                level=level,
                format=_format_callable,
                rotation="00:00",
                retention=settings.log_file_retention,
                enqueue=True,
                backtrace=False,
                diagnose=False,
                catch=True,
            )
        except Exception as exc:
            # Fail-fast wrapping: ANY exception class raised by ``logger.add``
            # must surface as RuntimeError carrying the original error class
            # and target path, per the plan's Must-Have contract. We do not
            # narrow this to (OSError, ValueError) because Loguru can raise
            # arbitrary exception classes during sink construction.
            raise RuntimeError(
                f"Failed to initialize log file sink at {log_path!s}: {type(exc).__name__}: {exc}"
            ) from exc

    # Stdlib intercept: route external library logs through Loguru sinks.
    root_logger = logging.getLogger()
    root_logger.handlers = [
        handler for handler in root_logger.handlers if not isinstance(handler, InterceptHandler)
    ]
    root_logger.addHandler(InterceptHandler())
    root_logger.setLevel(level)

    for name in _THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    # Deterministic flush of enqueued sinks at process exit.
    atexit.register(_loguru_logger.complete)

    _state["configured"] = True


def get_logger(name: str) -> Any:
    """Return a Loguru-compatible logger whose ``record['name']`` is ``name``.

    Loguru normally derives ``name`` from the caller's module via stack
    introspection. The facade pins it to the supplied value so call sites that
    used to pass ``logging.getLogger(__name__)`` keep their identity in the
    serialized JSON envelope.
    """
    return _loguru_logger.patch(lambda record: record.update(name=name))  # type: ignore[call-arg]
