from __future__ import annotations

import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest

from venturescope.db.engine import SessionLocal, get_engine
from venturescope.db.models import Base, Conversation
from venturescope.db.repositories import ConversationRepo, MessageRepo, SnapshotRepo


@pytest.fixture(scope="module", autouse=True)
def _schema() -> Iterator[None]:
    engine = get_engine()
    Base.metadata.create_all(engine)
    yield


@pytest.fixture
def conversation_id() -> Iterator[uuid.UUID]:
    with SessionLocal() as session:
        conv = Conversation()
        session.add(conv)
        session.commit()
        conv_id = conv.id
    try:
        yield conv_id
    finally:
        with SessionLocal() as session:
            obj = session.get(Conversation, conv_id)
            if obj is not None:
                session.delete(obj)
                session.commit()


def test_conversation_create_and_get() -> None:
    with SessionLocal() as session:
        conv = ConversationRepo.create(session, title="demo")
        session.commit()
        conv_id = conv.id

    try:
        with SessionLocal() as session:
            fetched = ConversationRepo.get(session, conv_id)
            assert fetched is not None
            assert fetched.title == "demo"
            assert fetched.status == "active"
    finally:
        with SessionLocal() as session:
            obj = session.get(Conversation, conv_id)
            if obj is not None:
                session.delete(obj)
                session.commit()


def test_conversation_list_recent_and_status(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        recent = ConversationRepo.list_recent(session, limit=50)
        assert any(c.id == conversation_id for c in recent)

    with SessionLocal() as session:
        ConversationRepo.set_status(session, conversation_id, "finalized")
        session.commit()

    with SessionLocal() as session:
        fetched = ConversationRepo.get(session, conversation_id)
        assert fetched is not None
        assert fetched.status == "finalized"


def test_conversation_latest_and_delete() -> None:
    with SessionLocal() as session:
        conv = ConversationRepo.create(session, title="delete me")
        MessageRepo.append_user(session, conv.id, "hello")
        session.commit()
        conv_id = conv.id

    with SessionLocal() as session:
        latest = ConversationRepo.latest(session)
        assert latest is not None
        assert latest.id == conv_id

    with SessionLocal() as session:
        assert ConversationRepo.delete(session, conv_id) is True
        session.commit()

    with SessionLocal() as session:
        assert ConversationRepo.get(session, conv_id) is None
        assert MessageRepo.list_for(session, conv_id) == []
        assert ConversationRepo.delete(session, conv_id) is False


def test_set_detected_profile(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        ConversationRepo.set_detected_profile(session, conversation_id, "saas", 0.87)
        session.commit()

    with SessionLocal() as session:
        fetched = ConversationRepo.get(session, conversation_id)
        assert fetched is not None
        assert fetched.detected_profile == "saas"
        assert fetched.detected_profile_confidence == pytest.approx(0.87)


def test_set_title_if_empty_fills_when_null(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        fetched = ConversationRepo.get(session, conversation_id)
        assert fetched is not None
        assert fetched.title is None

    with SessionLocal() as session:
        ConversationRepo.set_title_if_empty(session, conversation_id, "first-title")
        session.commit()

    with SessionLocal() as session:
        fetched = ConversationRepo.get(session, conversation_id)
        assert fetched is not None
        assert fetched.title == "first-title"

    with SessionLocal() as session:
        ConversationRepo.set_title_if_empty(session, conversation_id, "second-title")
        session.commit()

    with SessionLocal() as session:
        fetched = ConversationRepo.get(session, conversation_id)
        assert fetched is not None
        assert fetched.title == "first-title"


def test_set_title_if_empty_fills_when_empty_string() -> None:
    with SessionLocal() as session:
        conv = ConversationRepo.create(session, title="")
        session.commit()
        conv_id = conv.id

    try:
        with SessionLocal() as session:
            ConversationRepo.set_title_if_empty(session, conv_id, "filled")
            session.commit()

        with SessionLocal() as session:
            fetched = ConversationRepo.get(session, conv_id)
            assert fetched is not None
            assert fetched.title == "filled"
    finally:
        with SessionLocal() as session:
            obj = session.get(Conversation, conv_id)
            if obj is not None:
                session.delete(obj)
                session.commit()


def test_append_user_assigns_sequential_seq(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        m0 = MessageRepo.append_user(session, conversation_id, "hello")
        m1 = MessageRepo.append_user(session, conversation_id, "world")
        session.commit()
        assert m0.seq == 0
        assert m1.seq == 1
        assert m0.turn_status == "processing"


def test_append_user_idempotent_by_client_message_id(conversation_id: uuid.UUID) -> None:
    cmid = f"cmid-{uuid.uuid4()}"
    with SessionLocal() as session:
        first = MessageRepo.append_user(session, conversation_id, "idempotent", cmid)
        session.commit()
        first_id = first.id
        first_seq = first.seq

    with SessionLocal() as session:
        second = MessageRepo.append_user(session, conversation_id, "different content", cmid)
        session.commit()
        assert second.id == first_id
        assert second.seq == first_seq
        assert second.content == "idempotent"

    with SessionLocal() as session:
        messages = MessageRepo.list_for(session, conversation_id)
        matching = [m for m in messages if m.client_message_id == cmid]
        assert len(matching) == 1


def test_append_assistant_and_list_ordered(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        MessageRepo.append_user(session, conversation_id, "q1")
        MessageRepo.append_assistant(session, conversation_id, "a1")
        MessageRepo.append_user(session, conversation_id, "q2")
        MessageRepo.append_assistant(session, conversation_id, "a2", {"note": "x"})
        session.commit()

    with SessionLocal() as session:
        messages = MessageRepo.list_for(session, conversation_id)
        seqs = [m.seq for m in messages]
        assert seqs == sorted(seqs)
        roles = [m.role for m in messages]
        assert roles == ["user", "assistant", "user", "assistant"]
        assert messages[-1].meta == {"note": "x"}


def test_mark_turn_status_sets_status(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        msg = MessageRepo.append_user(session, conversation_id, "pending")
        session.commit()
        msg_id = msg.id

    with SessionLocal() as session:
        MessageRepo.mark_turn_status(session, msg_id, "complete")
        session.commit()

    with SessionLocal() as session:
        messages = MessageRepo.list_for(session, conversation_id)
        target = next(m for m in messages if m.id == msg_id)
        assert target.turn_status == "complete"


def test_mark_turn_status_meta_patch_merges(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        msg = MessageRepo.append_user(session, conversation_id, "patchable")
        session.commit()
        msg_id = msg.id

    with SessionLocal() as session:
        MessageRepo.mark_turn_status(session, msg_id, "processing", {"first": 1})
        session.commit()

    with SessionLocal() as session:
        MessageRepo.mark_turn_status(session, msg_id, "complete", {"second": 2})
        session.commit()

    with SessionLocal() as session:
        messages = MessageRepo.list_for(session, conversation_id)
        target = next(m for m in messages if m.id == msg_id)
        assert target.turn_status == "complete"
        assert target.meta == {"first": 1, "second": 2}


def test_latest_user_turn_status_none_when_empty(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        result = MessageRepo.latest_user_turn_status(session, conversation_id)
        assert result is None


def test_latest_user_turn_status_returns_tuple(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        MessageRepo.append_user(session, conversation_id, "first")
        m_second = MessageRepo.append_user(session, conversation_id, "second")
        MessageRepo.append_assistant(session, conversation_id, "assistant-reply")
        session.commit()
        second_id = m_second.id

    with SessionLocal() as session:
        MessageRepo.mark_turn_status(session, second_id, "complete")
        session.commit()

    with SessionLocal() as session:
        result = MessageRepo.latest_user_turn_status(session, conversation_id)
        assert result is not None
        message_id, status = result
        assert message_id == second_id
        assert status == "complete"


def test_next_seq_concurrent_unique(conversation_id: uuid.UUID) -> None:
    worker_count = 8

    def worker(idx: int) -> int:
        with SessionLocal() as session:
            msg = MessageRepo.append_user(session, conversation_id, f"worker-{idx}")
            session.commit()
            return msg.seq

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        results = list(pool.map(worker, range(worker_count)))

    assert len(results) == worker_count
    assert len(set(results)) == worker_count
    assert sorted(results) == list(range(worker_count))


def test_snapshot_create_and_latest(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        assistant_msg = MessageRepo.append_assistant(session, conversation_id, "schema v1")
        SnapshotRepo.create(
            session,
            conversation_id,
            assistant_msg.id,
            {"version": 1, "fields": {}},
        )
        session.commit()

    with SessionLocal() as session:
        assistant_msg2 = MessageRepo.append_assistant(session, conversation_id, "schema v2")
        SnapshotRepo.create(
            session,
            conversation_id,
            assistant_msg2.id,
            {"version": 2, "fields": {"name": "acme"}},
        )
        session.commit()
        latest_message_id = assistant_msg2.id

    with SessionLocal() as session:
        latest = SnapshotRepo.latest(session, conversation_id)
        assert latest is not None
        assert latest.message_id == latest_message_id
        assert latest.business_schema["version"] == 2


def test_snapshot_latest_none_when_empty(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        latest = SnapshotRepo.latest(session, conversation_id)
        assert latest is None
