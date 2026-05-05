from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.exc import IntegrityError

from venturescope.db.engine import SessionLocal, get_engine
from venturescope.db.models import Base, Conversation, Message, SchemaSnapshot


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


def test_table_names() -> None:
    assert Conversation.__tablename__ == "conversations"
    assert Message.__tablename__ == "messages"
    assert SchemaSnapshot.__tablename__ == "schema_snapshots"


def test_conversation_has_no_legacy_runtime_columns() -> None:
    legacy_attr = "current_" + "question_index"
    assert not hasattr(Conversation, legacy_attr)
    column_names = {c.name for c in Conversation.__table__.columns}
    assert legacy_attr not in column_names


def test_unique_conversation_seq(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        session.add(
            Message(
                conversation_id=conversation_id,
                seq=0,
                role="user",
                content="first",
            )
        )
        session.commit()

    with SessionLocal() as session:
        session.add(
            Message(
                conversation_id=conversation_id,
                seq=0,
                role="user",
                content="duplicate seq",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()


def test_partial_unique_client_message_id(conversation_id: uuid.UUID) -> None:
    client_id = f"cmid-{uuid.uuid4()}"

    with SessionLocal() as session:
        session.add(
            Message(
                conversation_id=conversation_id,
                seq=10,
                role="user",
                content="first",
                client_message_id=client_id,
            )
        )
        session.commit()

    with SessionLocal() as session:
        session.add(
            Message(
                conversation_id=conversation_id,
                seq=11,
                role="user",
                content="second",
                client_message_id=client_id,
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()


def test_null_client_message_ids_not_constrained(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        session.add(
            Message(
                conversation_id=conversation_id,
                seq=20,
                role="user",
                content="a",
                client_message_id=None,
            )
        )
        session.add(
            Message(
                conversation_id=conversation_id,
                seq=21,
                role="user",
                content="b",
                client_message_id=None,
            )
        )
        session.commit()
