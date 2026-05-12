"""Tests for conversation ID context helpers."""

from __future__ import annotations

import threading
from contextvars import copy_context

import pytest

from venturescope.llm.context import (
    conversation_id_scope,
    conversation_id_var,
    current_conversation_id,
)


def test_current_conversation_id_defaults_to_unknown() -> None:
    assert conversation_id_var.get() is None
    assert current_conversation_id() == "unknown"


def test_nested_scopes_restore_outer_value() -> None:
    assert current_conversation_id() == "unknown"

    with conversation_id_scope("abc"):
        assert current_conversation_id() == "abc"

    with conversation_id_scope("outer"):
        assert current_conversation_id() == "outer"

        with conversation_id_scope("inner"):
            assert current_conversation_id() == "inner"

        assert current_conversation_id() == "outer"

    assert current_conversation_id() == "unknown"


def test_scope_resets_after_exception() -> None:
    with pytest.raises(RuntimeError):
        with conversation_id_scope("boom"):
            assert current_conversation_id() == "boom"
            raise RuntimeError("fail")

    assert current_conversation_id() == "unknown"


def test_two_threads_keep_isolated_conversation_ids() -> None:
    results: list[tuple[str, str, str, str | None]] = []
    lock = threading.Lock()

    def worker(label: str, value: str) -> None:
        with conversation_id_scope(value):
            copied = copy_context()

            def read_in_copied_context() -> tuple[str, str, str, str | None]:
                return (
                    label,
                    current_conversation_id(),
                    current_conversation_id(),
                    conversation_id_var.get(),
                )

            result = copied.run(read_in_copied_context)
            with lock:
                results.append(result)

    threads = [
        threading.Thread(target=worker, args=("thread-a", "alpha")),
        threading.Thread(target=worker, args=("thread-b", "beta")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(results) == [
        ("thread-a", "alpha", "alpha", "alpha"),
        ("thread-b", "beta", "beta", "beta"),
    ]
    assert current_conversation_id() == "unknown"
