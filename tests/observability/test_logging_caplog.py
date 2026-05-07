from __future__ import annotations

import logging

import pytest

from venturescope.config import Settings


def test_loguru_records_are_visible_to_pytest_caplog(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge,
) -> None:
    """Keep compatibility with tests/test_manager.py::test_no_raw_content_in_logs."""
    app_logger = loguru_caplog_bridge(
        Settings(database_url="sqlite:///:memory:", app_log_level="DEBUG"),
        logger_name="venturescope.conversation.manager",
    )

    with caplog.at_level(logging.DEBUG, logger="venturescope.conversation.manager"):
        app_logger.bind(conversation_id="conv-caplog", message_id="msg-caplog").info(
            "turn.user_persisted"
        )

    record = next(
        record for record in caplog.records if record.name == "venturescope.conversation.manager"
    )
    assert record.levelname == "INFO"
    assert record.getMessage() == "turn.user_persisted"
    assert record.__dict__["conversation_id"] == "conv-caplog"
    assert record.__dict__["message_id"] == "msg-caplog"
