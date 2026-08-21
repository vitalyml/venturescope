from __future__ import annotations

import builtins
import importlib
import sys
from collections.abc import Generator
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _clear_modules() -> Generator[None, None, None]:
    yield
    for name in [
        "venturescope.app",
        "venturescope.router.app",
        "venturescope.router.evaluator",
        "venturescope.conversation.checkpointer_setup",
        "alembic.env",
    ]:
        sys.modules.pop(name, None)


def test_entrypoint_imports_do_not_configure_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_configure_logging(*args: object, **kwargs: object) -> None:
        calls.append("configured")

    observability_logging = importlib.import_module("venturescope.observability.logging")
    monkeypatch.setattr(observability_logging, "configure_logging", fake_configure_logging)

    for module_name in [
        "venturescope.app",
        "venturescope.router.app",
        "venturescope.router.evaluator",
        "venturescope.conversation.checkpointer_setup",
    ]:
        importlib.import_module(module_name)

    assert calls == []


def test_app_main_configures_logging_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_configure_logging(*args: object, **kwargs: object) -> None:
        calls.append("configured")

    sys.modules.pop("venturescope.app", None)
    app_module = importlib.import_module("venturescope.app")
    monkeypatch.setattr(app_module, "configure_logging", fake_configure_logging)
    monkeypatch.setattr(app_module, "get_settings", lambda: object())
    monkeypatch.setattr(app_module, "check_db", lambda: True)
    monkeypatch.setattr(app_module, "get_checkpointer_pool", lambda: object())

    class _History:
        messages: list[object] = []
        status = "active"

    class _Manager:
        def latest_conversation_id(self):
            return None

        def start_conversation(self):
            return "conv-1"

        def load_history(self, conv_id):
            return _History()

        def list_conversations(self):
            return []

        def active_suggested_answers(self, conv_id):
            return []

        def active_router_distribution(self, conv_id):
            return None

        def active_decomposition_plan(self, conv_id):
            return []

    monkeypatch.setattr(app_module, "get_manager", lambda pool: _Manager())

    app_state = {
        "conversation_id": "conv-1",
        "turn_in_flight": False,
    }

    class _FakeStreamlit:
        session_state = app_state
        query_params = {"conv": "conv-1"}

        class _Sidebar:
            def __enter__(self) -> _FakeStreamlit._Sidebar:
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

        sidebar = _Sidebar()

        @staticmethod
        def set_page_config(**kwargs: object) -> None:
            return None

        @staticmethod
        @staticmethod
        def title(*args: object, **kwargs: object) -> None:
            return None

        @staticmethod
        def subheader(*args: object, **kwargs: object) -> None:
            return None

        @staticmethod
        def markdown(*args: object, **kwargs: object) -> None:
            return None

        @staticmethod
        def error(*args: object, **kwargs: object) -> None:
            return None

        @staticmethod
        def write(*args: object, **kwargs: object) -> None:
            return None

        @staticmethod
        def button(*args: object, **kwargs: object) -> bool:
            return False

        @staticmethod
        def chat_input(*args: object, **kwargs: object) -> None:
            return None

        @staticmethod
        def chat_message(*args: object, **kwargs: object):
            return nullcontext()

        @staticmethod
        def columns(*args: object, **kwargs: object) -> list[object]:
            return []

        @staticmethod
        def container(*args: object, **kwargs: object):
            return nullcontext()

        @staticmethod
        def rerun() -> None:
            return None

        @staticmethod
        def html(*args: object, **kwargs: object) -> None:
            return None

        @staticmethod
        def warning(*args: object, **kwargs: object) -> None:
            return None

        @staticmethod
        def radio(*args: object, **kwargs: object) -> str:
            # First option from the sidebar view toggle; keeps the test
            # on the Conversations branch.
            opts: Any = kwargs.get("options")
            if opts is None and len(args) > 1:
                opts = args[1]
            if not opts:
                return ""
            return str(list(opts)[0])

    monkeypatch.setattr(app_module, "st", _FakeStreamlit())

    app_module.main()

    assert calls == ["configured"]


def test_router_main_configures_logging_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_configure_logging(*args: object, **kwargs: object) -> None:
        calls.append("configured")

    sys.modules.pop("venturescope.router.app", None)
    router_app_module = importlib.import_module("venturescope.router.app")
    monkeypatch.setattr(router_app_module, "configure_logging", fake_configure_logging)
    monkeypatch.setattr(router_app_module, "get_settings", lambda: object())

    class _FakeStreamlit:
        session_state = SimpleNamespace(
            router_session=None,
            router_step=None,
            setdefault=lambda *args, **kwargs: None,
        )

        @staticmethod
        def set_page_config(**kwargs: object) -> None:
            return None

        @staticmethod
        def form(*args: object, **kwargs: object):
            return nullcontext()

        @staticmethod
        def text_area(*args: object, **kwargs: object) -> str:
            return ""

        @staticmethod
        def form_submit_button(*args: object, **kwargs: object) -> bool:
            return False

    monkeypatch.setattr(router_app_module, "st", _FakeStreamlit())

    router_app_module.main()

    assert calls == ["configured"]


def test_evaluator_main_configures_logging_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_configure_logging(*args: object, **kwargs: object) -> None:
        calls.append("configured")

    sys.modules.pop("venturescope.router.evaluator", None)
    evaluator_module = importlib.import_module("venturescope.router.evaluator")
    monkeypatch.setattr(evaluator_module, "configure_logging", fake_configure_logging)
    monkeypatch.setattr(evaluator_module, "get_settings", lambda: object())
    monkeypatch.setattr(
        evaluator_module.ArgumentParser,
        "parse_args",
        lambda self: SimpleNamespace(
            output=None,
            agent_model="x",
            classifier_model="y",
            max_questions=None,
            skip_sparse_question_classifier=False,
        ),
    )
    monkeypatch.setattr(
        evaluator_module,
        "run_and_save_evaluation",
        lambda **kwargs: (
            [],
            evaluator_module.EvalSummary(
                accuracy_by_group={},
                mean_abs_calibration_error=None,
                calibration_rows=0,
                labeled_rows=0,
                confidence_bins={},
                questions_by_group={},
                sparse_product_question_fraction=0.0,
                sparse_product_question_count=0,
                sparse_rows=0,
                phrasing_consistency={},
                mean_phrasing_consistency=0.0,
                mismatches=[],
            ),
            SimpleNamespace(path="/tmp/eval.json"),
        ),
    )
    monkeypatch.setattr(builtins, "print", lambda *args, **kwargs: None)

    evaluator_module.main()

    assert calls == ["configured"]


def test_checkpointer_setup_main_configures_logging_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_configure_logging(*args: object, **kwargs: object) -> None:
        calls.append("configured")

    sys.modules.pop("venturescope.conversation.checkpointer_setup", None)
    checkpointer_setup_module = importlib.import_module(
        "venturescope.conversation.checkpointer_setup"
    )
    monkeypatch.setattr(checkpointer_setup_module, "configure_logging", fake_configure_logging)
    monkeypatch.setattr(
        checkpointer_setup_module,
        "get_settings",
        lambda: SimpleNamespace(langgraph_schema="langgraph"),
    )
    monkeypatch.setattr(
        checkpointer_setup_module,
        "build_checkpointer_pool",
        lambda settings: SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(checkpointer_setup_module, "setup_checkpointer", lambda pool, schema: None)
    monkeypatch.setattr(builtins, "print", lambda *args, **kwargs: None)

    assert checkpointer_setup_module.main() == 0
    assert calls == ["configured"]
