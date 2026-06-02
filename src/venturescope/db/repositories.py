"""Thin session-scoped repositories for conversations, messages, and snapshots."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Select, delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from venturescope.db.models import (
    Conversation,
    Message,
    PaywallPayment,
    SchemaSnapshot,
    SearchCache,
)


class ConversationRepo:
    @staticmethod
    def create(
        session: Session,
        *,
        title: str | None = None,
        detected_profile: str | None = None,
        detected_profile_confidence: float | None = None,
    ) -> Conversation:
        conversation = Conversation(
            title=title,
            detected_profile=detected_profile,
            detected_profile_confidence=detected_profile_confidence,
        )
        session.add(conversation)
        session.flush()
        return conversation

    @staticmethod
    def get(session: Session, conversation_id: uuid.UUID) -> Conversation | None:
        return session.get(Conversation, conversation_id)

    @staticmethod
    def list_recent(session: Session, *, limit: int = 50) -> list[Conversation]:
        stmt: Select[tuple[Conversation]] = (
            select(Conversation).order_by(Conversation.updated_at.desc()).limit(limit)
        )
        return list(session.scalars(stmt).all())

    @staticmethod
    def latest(session: Session) -> Conversation | None:
        stmt = select(Conversation).order_by(Conversation.updated_at.desc()).limit(1)
        return session.scalars(stmt).first()

    @staticmethod
    def delete(session: Session, conversation_id: uuid.UUID) -> bool:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            return False
        session.delete(conversation)
        session.flush()
        return True

    @staticmethod
    def set_detected_profile(
        session: Session,
        conversation_id: uuid.UUID,
        profile: str | None,
        confidence: float | None,
    ) -> None:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            return
        conversation.detected_profile = profile
        conversation.detected_profile_confidence = confidence
        session.flush()

    @staticmethod
    def set_status(
        session: Session,
        conversation_id: uuid.UUID,
        status: str,
    ) -> None:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            return
        conversation.status = status
        session.flush()

    @staticmethod
    def set_title_if_empty(
        session: Session,
        conversation_id: uuid.UUID,
        title: str,
    ) -> None:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            return
        if conversation.title is None or conversation.title == "":
            conversation.title = title
            session.flush()

    @staticmethod
    def is_unlocked(session: Session, conversation_id: uuid.UUID) -> bool:
        """Return ``True`` iff the conversation row exists and has ``unlocked_at`` set.

        Simple PK-based read, no caching, no session-state coupling. Callers
        own the transaction lifecycle and pass an explicit ``Session``.
        """
        stmt = select(Conversation.unlocked_at).where(Conversation.id == conversation_id)
        row = session.execute(stmt).first()
        if row is None:
            return False
        return row[0] is not None

    @staticmethod
    def get_unlock_signature(session: Session, conversation_id: uuid.UUID) -> str | None:
        """Return the on-chain ``payment_signature`` that unlocked the conversation, or ``None``.

        Returns ``None`` if the conversation does not exist or has not been unlocked.
        """
        stmt = select(Conversation.payment_signature).where(Conversation.id == conversation_id)
        row = session.execute(stmt).first()
        if row is None:
            return None
        return row[0]


class MessageRepo:
    @staticmethod
    def next_seq(session: Session, conversation_id: uuid.UUID) -> int:
        """Allocate the next ``seq`` for ``conversation_id``.

        Postgres rejects ``FOR UPDATE`` on queries using aggregate functions,
        so concurrent allocations are serialized by first locking the parent
        ``conversations`` row ``FOR UPDATE`` and then computing
        ``coalesce(max(seq), -1) + 1`` over the ``messages`` table. Callers
        must issue the subsequent ``INSERT`` within the same transaction.
        """
        lock_stmt = (
            select(Conversation.id).where(Conversation.id == conversation_id).with_for_update()
        )
        session.execute(lock_stmt).scalar_one()

        next_stmt = select(func.coalesce(func.max(Message.seq), -1) + 1).where(
            Message.conversation_id == conversation_id
        )
        value = session.execute(next_stmt).scalar_one()
        return int(value)

    @classmethod
    def append_user(
        cls,
        session: Session,
        conversation_id: uuid.UUID,
        content: str,
        client_message_id: str | None = None,
    ) -> Message:
        if client_message_id is not None:
            existing_stmt = select(Message).where(
                Message.conversation_id == conversation_id,
                Message.client_message_id == client_message_id,
            )
            existing = session.scalars(existing_stmt).first()
            if existing is not None:
                return existing

        seq = cls.next_seq(session, conversation_id)
        message = Message(
            conversation_id=conversation_id,
            seq=seq,
            role="user",
            content=content,
            client_message_id=client_message_id,
            turn_status="processing",
        )
        session.add(message)
        session.flush()
        return message

    @classmethod
    def append_assistant(
        cls,
        session: Session,
        conversation_id: uuid.UUID,
        content: str,
        meta: dict[str, Any] | None = None,
    ) -> Message:
        seq = cls.next_seq(session, conversation_id)
        message = Message(
            conversation_id=conversation_id,
            seq=seq,
            role="assistant",
            content=content,
            meta=meta,
        )
        session.add(message)
        session.flush()
        return message

    @staticmethod
    def list_for(session: Session, conversation_id: uuid.UUID) -> list[Message]:
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.seq.asc())
        )
        return list(session.scalars(stmt).all())

    @staticmethod
    def mark_turn_status(
        session: Session,
        message_id: uuid.UUID,
        status: str,
        meta_patch: dict[str, Any] | None = None,
    ) -> None:
        message = session.get(Message, message_id)
        if message is None:
            return
        message.turn_status = status
        if meta_patch:
            merged: dict[str, Any] = dict(message.meta) if message.meta else {}
            merged.update(meta_patch)
            message.meta = merged
            flag_modified(message, "meta")
        session.flush()

    @staticmethod
    def latest_user_turn_status(
        session: Session,
        conversation_id: uuid.UUID,
    ) -> tuple[uuid.UUID, str] | None:
        stmt = (
            select(Message.id, Message.turn_status)
            .where(
                Message.conversation_id == conversation_id,
                Message.role == "user",
            )
            .order_by(Message.seq.desc())
            .limit(1)
        )
        row = session.execute(stmt).first()
        if row is None:
            return None
        message_id, turn_status = row
        if turn_status is None:
            return None
        return (message_id, turn_status)


class SnapshotRepo:
    @staticmethod
    def create(
        session: Session,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
        business_schema_json: dict[str, Any],
    ) -> SchemaSnapshot:
        snapshot = SchemaSnapshot(
            conversation_id=conversation_id,
            message_id=message_id,
            business_schema=business_schema_json,
        )
        session.add(snapshot)
        session.flush()
        return snapshot

    @staticmethod
    def latest(session: Session, conversation_id: uuid.UUID) -> SchemaSnapshot | None:
        stmt = (
            select(SchemaSnapshot)
            .where(SchemaSnapshot.conversation_id == conversation_id)
            .order_by(SchemaSnapshot.created_at.desc(), SchemaSnapshot.id.desc())
            .limit(1)
        )
        return session.scalars(stmt).first()


class SearchCacheRepo:
    """Persistent cache for ``search_sub_metric`` lookups.

    All methods are static and session-scoped. Cache hits and negative cache
    entries (``evidence_json IS NULL``) are both honored on read; the
    ``max_age_days`` filter enforces TTL at read time so stale rows are
    ignored even before ``purge_older_than`` deletes them.
    """

    @staticmethod
    def get(
        session: Session,
        cache_key: str,
        *,
        max_age_days: int = 30,
    ) -> SearchCache | None:
        threshold = func.now() - func.make_interval(0, 0, 0, max_age_days)
        stmt: Select[tuple[SearchCache]] = (
            select(SearchCache)
            .where(SearchCache.cache_key == cache_key)
            .where(SearchCache.created_at >= threshold)
        )
        return session.scalars(stmt).first()

    @staticmethod
    def put(
        session: Session,
        cache_key: str,
        *,
        query: str,
        measurement_spec: str | None,
        location: str,
        currency: str,
        evidence_json: dict[str, Any] | None,
    ) -> None:
        stmt = pg_insert(SearchCache).values(
            cache_key=cache_key,
            query=query,
            measurement_spec=measurement_spec,
            location=location,
            currency=currency,
            evidence_json=evidence_json,
        )
        # Refresh stored payload AND created_at on conflict so the new write
        # extends the TTL window — last writer wins on identical keys.
        stmt = stmt.on_conflict_do_update(
            index_elements=[SearchCache.cache_key],
            set_={
                "query": stmt.excluded.query,
                "measurement_spec": stmt.excluded.measurement_spec,
                "location": stmt.excluded.location,
                "currency": stmt.excluded.currency,
                "evidence_json": stmt.excluded.evidence_json,
                "created_at": func.now(),
            },
        )
        session.execute(stmt)
        session.flush()

    @staticmethod
    def purge_older_than(session: Session, *, days: int = 30) -> int:
        threshold = func.now() - func.make_interval(0, 0, 0, days)
        stmt = delete(SearchCache).where(SearchCache.created_at < threshold)
        result = session.execute(stmt)
        return int(getattr(result, "rowcount", 0) or 0)


__all__ = [
    "ConversationRepo",
    "MessageRepo",
    "PaymentRepo",
    "SearchCacheRepo",
    "SnapshotRepo",
]


class PaymentRepo:
    """Session-scoped repository for ``paywall_payments`` rows.

    All methods are ``@staticmethod`` and take an explicit ``session`` as
    their first argument; the caller owns the transaction lifecycle.
    ``mark_confirmed`` mirrors the lock-then-update pattern from
    :meth:`MessageRepo.next_seq` to serialise concurrent confirmations
    against the same parent ``Conversation`` row.
    """

    @staticmethod
    def create_intent(
        session: Session,
        *,
        conversation_id: uuid.UUID,
        reference_pubkey: str,
        merchant_pubkey: str,
        usdc_mint: str,
        amount_atomic: int,
        ttl_seconds: int,
    ) -> PaywallPayment:
        now = datetime.now(tz=UTC)
        intent = PaywallPayment(
            conversation_id=conversation_id,
            reference_pubkey=reference_pubkey,
            merchant_pubkey=merchant_pubkey,
            usdc_mint=usdc_mint,
            amount_atomic=amount_atomic,
            status="pending",
            expires_at=now + timedelta(seconds=ttl_seconds),
        )
        session.add(intent)
        session.flush()
        return intent

    @staticmethod
    def get_by_reference(
        session: Session,
        reference_pubkey: str,
    ) -> PaywallPayment | None:
        stmt = select(PaywallPayment).where(PaywallPayment.reference_pubkey == reference_pubkey)
        return session.scalars(stmt).first()

    @staticmethod
    def get_pending_for_conversation(
        session: Session,
        conversation_id: uuid.UUID,
    ) -> list[PaywallPayment]:
        stmt = (
            select(PaywallPayment)
            .where(
                PaywallPayment.conversation_id == conversation_id,
                PaywallPayment.status == "pending",
                PaywallPayment.expires_at > func.now(),
            )
            .order_by(PaywallPayment.created_at.asc())
        )
        return list(session.scalars(stmt).all())

    @staticmethod
    def mark_expired(session: Session, reference_pubkey: str) -> None:
        payment = PaymentRepo.get_by_reference(session, reference_pubkey)
        if payment is None or payment.status != "pending":
            return
        payment.status = "expired"
        session.flush()

    @staticmethod
    def mark_confirmed(
        session: Session,
        reference_pubkey: str,
        signature: str,
    ) -> PaywallPayment:
        """Atomically confirm ``reference_pubkey``'s intent with ``signature``.

        Locks the parent ``Conversation`` row ``FOR UPDATE`` (mirroring
        :meth:`MessageRepo.next_seq`) so two concurrent confirmations on
        the same conversation serialise. Idempotent: a second call with
        the same arguments returns the already-confirmed row unchanged
        and never overwrites the conversation's ``unlocked_at``.
        """
        payment = PaymentRepo.get_by_reference(session, reference_pubkey)
        if payment is None:
            raise LookupError(f"paywall_payments row not found for reference {reference_pubkey!r}")

        if payment.status == "confirmed":
            return payment

        conv_id = payment.conversation_id
        if conv_id is not None:
            lock_stmt = select(Conversation.id).where(Conversation.id == conv_id).with_for_update()
            session.execute(lock_stmt).scalar_one()

        now = datetime.now(tz=UTC)
        payment.status = "confirmed"
        payment.payment_signature = signature
        payment.confirmed_at = now

        if conv_id is not None:
            conversation = session.get(Conversation, conv_id)
            if conversation is not None and conversation.unlocked_at is None:
                conversation.unlocked_at = now
                conversation.payment_signature = signature

        session.flush()
        return payment
