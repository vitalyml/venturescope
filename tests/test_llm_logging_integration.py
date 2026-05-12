"""End-to-end integration tests for LLM invocation logging.

These tests exercise the LoggingLLMClient through ConversationManager turns,
the LangChain adapter, parallel-thread isolation via copy_context(), and the
planner's overrides-based build_llm() call path.

No network calls are made; the LLM is always a FakeLLMClient. Postgres + the
LangGraph PostgresSaver checkpointer are reused from the existing manager
test fixtures.
"""

from __future__ import annotations

import contextvars
import logging
import subprocess
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from venturescope import config as app_config
from venturescope.config import get_settings
from venturescope.conversation.checkpointer import (
    build_checkpointer,
    build_checkpointer_pool,
    setup_checkpointer,
)
from venturescope.conversation.graph import build_graph
from venturescope.conversation.manager import ConversationManager
from venturescope.conversation.router_adapter import (
    RouterAdapterSession,
    RouterTurn,
    RoutingResult,
)
from venturescope.db.engine import SessionLocal, get_engine
from venturescope.db.models import Base, Conversation
from venturescope.llm.context import conversation_id_scope
from venturescope.llm.factory import LLMOverrides, build_llm
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.langchain_adapter import LLMClientChatModel
from venturescope.llm.logging_decorator import LoggingLLMClient
from venturescope.planner import agent as planner_agent
from venturescope.planner.config import get_planner_settings
from venturescope.planner.schema import PlannerDecision

_INVOCATION_LOGGER = "venturescope.llm.invocation"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _invocation_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.getMessage() == "llm.invocation"]


def _extra(record: logging.LogRecord, field: str) -> Any:
    return getattr(record, field)


@pytest.fixture(scope="module", autouse=True)
def _schema() -> Iterator[None]:
    engine = get_engine()
    Base.metadata.create_all(engine)
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    try:
        setup_checkpointer(pool, settings.langgraph_schema)
    finally:
        pool.close()
    yield


@pytest.fixture(autouse=True)
def _reset_planner_caches() -> Iterator[None]:
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()
    app_config.get_settings.cache_clear()
    yield
    planner_agent._llm.cache_clear()
    get_planner_settings.cache_clear()
    app_config.get_settings.cache_clear()


@pytest.fixture
def install_fake_llm(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Install a FakeLLMClient wrapped in LoggingLLMClient as planner._llm()."""

    def _install(client: FakeLLMClient) -> LoggingLLMClient:
        monkeypatch.setenv("VENTURESCOPE_FAKE_LLM", "1")
        app_config.get_settings.cache_clear()
        planner_agent._llm.cache_clear()
        settings = get_settings()
        wrapped = LoggingLLMClient(
            client,
            max_payload_chars=settings.llm_log_max_payload_chars,
        )
        monkeypatch.setattr(planner_agent, "_llm", lambda: wrapped)
        return wrapped

    yield _install
    app_config.get_settings.cache_clear()


class _FixedConversationRouter:
    def __init__(self, profile_name: str) -> None:
        self.profile_name = profile_name

    def advance(
        self,
        user_text: str,
        session_payload: RouterAdapterSession | None,
    ) -> RouterTurn:
        del user_text, session_payload
        return RouterTurn(
            routing_result=RoutingResult(
                profile_name=self.profile_name,
                confidence=1.0,
                rationale=f"fixed router selected {self.profile_name}",
                raw={"name": self.profile_name},
            )
        )


def _wipe_conversation(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        conv = session.get(Conversation, conversation_id)
        if conv is not None:
            session.delete(conv)
            session.commit()


@pytest.fixture
def scrubber() -> Iterator[list[uuid.UUID]]:
    created: list[uuid.UUID] = []
    yield created
    for cid in created:
        _wipe_conversation(cid)


def _build_manager(profile: str = "subscription_recurring") -> tuple[ConversationManager, Any]:
    settings = get_settings()
    pool = build_checkpointer_pool(settings)
    checkpointer = build_checkpointer(pool)
    router = _FixedConversationRouter(profile)
    graph = build_graph(router, checkpointer)
    manager = ConversationManager(SessionLocal, graph, pool, router)
    return manager, pool


def _ask(question: str) -> PlannerDecision:
    return PlannerDecision(
        action="ask_user",
        target_field="revenue_streams[0].price_per_unit",
        user_question=question,
        reasoning="user-only field",
    )


def test_manager_turn_logs_conversation_id(
    install_fake_llm: Any,
    scrubber: list[uuid.UUID],
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    """Scenario 1+2: manager turn emits llm.invocation records tagged with the
    active conversation_id, and each record has a usage dict with the
    expected five keys."""
    install_fake_llm(FakeLLMClient(structured_responses=[_ask("What is your monthly price?")]))
    loguru_caplog_bridge(get_settings(), logger_name=_INVOCATION_LOGGER)

    manager, pool = _build_manager()
    try:
        conversation_id = manager.start_conversation()
        scrubber.append(conversation_id)

        with caplog.at_level(logging.INFO, logger=_INVOCATION_LOGGER):
            manager.handle_user_message(conversation_id, "I run a SaaS", "tag-0")

        records = _invocation_records(caplog)
        assert len(records) >= 1
        expected_id = str(conversation_id)
        for rec in records:
            assert _extra(rec, "conversation_id") == expected_id
            usage = _extra(rec, "usage")
            assert isinstance(usage, dict)
            assert set(usage.keys()) == {
                "input",
                "output",
                "cached_input",
                "reasoning",
                "total",
            }
    finally:
        pool.close()


def test_langchain_adapter_no_double_log(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    """Scenario 3: invoking LLMClientChatModel over a wrapped client emits
    exactly ONE llm.invocation record (the adapter must not log itself)."""
    loguru_caplog_bridge(get_settings(), logger_name=_INVOCATION_LOGGER)

    inner = FakeLLMClient(text_responses=["hi there"])
    wrapped = LoggingLLMClient(inner, max_payload_chars=0)
    chat_model = LLMClientChatModel(client=wrapped)

    with caplog.at_level(logging.INFO, logger=_INVOCATION_LOGGER):
        with conversation_id_scope("conv-adapter"):
            result = chat_model.invoke([SystemMessage(content="sys"), HumanMessage(content="usr")])

    assert "hi there" in str(result.content)
    records = _invocation_records(caplog)
    assert len(records) == 1, f"expected exactly one llm.invocation record, got {len(records)}"
    assert _extra(records[0], "conversation_id") == "conv-adapter"
    assert _extra(records[0], "method") == "complete"


def test_threads_keep_separate_conversation_ids(
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    """Scenario 4: two threads with distinct conversation_id_scopes do not
    cross-talk; each record carries its own thread's ID."""
    loguru_caplog_bridge(get_settings(), logger_name=_INVOCATION_LOGGER)

    inner_a = FakeLLMClient(text_responses=["resp-a"])
    inner_b = FakeLLMClient(text_responses=["resp-b"])
    client_a = LoggingLLMClient(inner_a, max_payload_chars=0)
    client_b = LoggingLLMClient(inner_b, max_payload_chars=0)

    start = threading.Event()

    def _run(client: LoggingLLMClient, conv_id: str) -> None:
        start.wait()
        with conversation_id_scope(conv_id):
            client.complete("sys", "usr")

    with caplog.at_level(logging.INFO, logger=_INVOCATION_LOGGER):
        ctx_a = contextvars.copy_context()
        ctx_b = contextvars.copy_context()
        t_a = threading.Thread(target=ctx_a.run, args=(_run, client_a, "conv-A"))
        t_b = threading.Thread(target=ctx_b.run, args=(_run, client_b, "conv-B"))
        t_a.start()
        t_b.start()
        start.set()
        t_a.join(timeout=5.0)
        t_b.join(timeout=5.0)

    records = _invocation_records(caplog)
    ids = sorted(_extra(r, "conversation_id") for r in records)
    assert ids == ["conv-A", "conv-B"], f"expected one record per thread with its own ID, got {ids}"


def test_no_old_prohibition_in_docs() -> None:
    """Scenario 5: the old anti-pattern wording must be removed from AGENTS.md
    and src/venturescope/. This complements Task 9; the assertion enforces
    doc-consistency once T9 lands."""
    result = subprocess.run(
        [
            "grep",
            "-r",
            "Do not log raw user",
            "AGENTS.md",
            "src/venturescope/",
        ],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, f"unexpected matches for the old prohibition:\n{result.stdout}"


def test_planner_overrides_path_is_logged(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loguru_caplog_bridge: Any,
) -> None:
    """Scenario 6: planner.agent._llm() routes through build_llm() with
    LLMOverrides; the resulting client must be a LoggingLLMClient and must
    emit exactly one llm.invocation record tagged with the active scope."""
    loguru_caplog_bridge(get_settings(), logger_name=_INVOCATION_LOGGER)

    monkeypatch.setenv("VENTURESCOPE_FAKE_LLM", "1")
    app_config.get_settings.cache_clear()
    get_planner_settings.cache_clear()
    planner_agent._llm.cache_clear()

    # Force from_env() to return a scripted FakeLLMClient so .complete() does
    # not raise; the wrapping happens inside build_llm() unchanged.
    monkeypatch.setattr(
        FakeLLMClient,
        "from_env",
        classmethod(lambda cls: FakeLLMClient(text_responses=["planner-ok"])),
    )

    client = planner_agent._llm()
    assert isinstance(client, LoggingLLMClient), (
        f"planner._llm() must return LoggingLLMClient, got {type(client).__name__}"
    )

    with caplog.at_level(logging.INFO, logger=_INVOCATION_LOGGER):
        with conversation_id_scope("conv-planner"):
            result = client.complete("sys", "usr")

    assert result == "planner-ok"
    records = _invocation_records(caplog)
    assert len(records) == 1, f"expected exactly one llm.invocation record, got {len(records)}"
    assert _extra(records[0], "conversation_id") == "conv-planner"


def test_planner_overrides_path_propagates_planner_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard for the overrides plumbing: build_llm() called with
    planner-style overrides still wraps the inner client. This pairs with
    scenario 6 and locks the structural contract."""
    monkeypatch.setenv("VENTURESCOPE_FAKE_LLM", "1")
    app_config.get_settings.cache_clear()

    settings = get_settings()
    built = build_llm(
        settings,
        overrides=LLMOverrides(model="gpt-x", timeout_s=12.0),
    )
    assert isinstance(built, LoggingLLMClient)
