from __future__ import annotations

import importlib
import io
import json
from collections.abc import Mapping
from typing import Any

from loguru import logger


def _observability_logging() -> Any:
    return importlib.import_module("venturescope.observability.logging")


def _as_mapping(payload: str | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(payload, str):
        return json.loads(payload)
    return payload


def _loguru_serialize_true_record() -> Mapping[str, Any]:
    sink = io.StringIO()
    sink_id = logger.add(sink, serialize=True, level="INFO")
    try:
        logger.bind(
            conversation_id="conv-serializer",
            message_id="msg-serializer",
            turn_status="processing",
            nested={"preserve": True},
        ).info("serializer equivalence probe")
    finally:
        logger.remove(sink_id)

    serialized = sink.getvalue().strip()
    assert serialized, "Loguru serialize=True emitted no baseline record"
    return json.loads(serialized)


def test_structured_serializer_matches_loguru_serialize_true_shape() -> None:
    """Future facade serializer must keep the JSON envelope Loguru users expect."""
    observability_logging = _observability_logging()
    baseline = _loguru_serialize_true_record()

    serialized = _as_mapping(observability_logging.serialize_loguru_record(baseline["record"]))

    assert set(serialized) == {"text", "record"}
    assert serialized["text"] == baseline["text"]
    assert serialized["record"]["message"] == "serializer equivalence probe"
    assert serialized["record"]["level"]["name"] == "INFO"
    assert serialized["record"]["extra"] == baseline["record"]["extra"]


def test_structured_serializer_preserves_exception_record_fields() -> None:
    observability_logging = _observability_logging()
    sink = io.StringIO()
    sink_id = logger.add(sink, serialize=True, level="ERROR")
    try:
        try:
            raise ValueError("serializer failure probe")
        except ValueError:
            logger.bind(error_class="ValueError", operation="serializer-test").exception(
                "exception probe"
            )
    finally:
        logger.remove(sink_id)

    baseline = json.loads(sink.getvalue().strip())
    serialized = _as_mapping(observability_logging.serialize_loguru_record(baseline["record"]))

    record = serialized["record"]
    assert record["message"] == "exception probe"
    assert record["level"]["name"] == "ERROR"
    assert record["exception"] is not None
    assert record["exception"]["type"] == "ValueError"
    assert record["extra"] == {"error_class": "ValueError", "operation": "serializer-test"}
