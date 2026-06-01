"""SQLAlchemy ORM models for the application's ``public`` schema tables."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

CONVERSATION_STATUSES = ("active", "finalized", "failed")
MESSAGE_ROLES = ("user", "assistant", "system")
TURN_STATUSES = ("processing", "complete", "failed")
PAYWALL_STATUSES = ("pending", "confirmed", "failed", "expired", "orphaned")


class Base(DeclarativeBase):
    pass


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'finalized', 'failed')",
            name="ck_conversations_status",
        ),
        {"schema": "public"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="active",
        server_default="active",
    )
    title: Mapped[str | None] = mapped_column(String(80), nullable=True)
    detected_profile: Mapped[str | None] = mapped_column(String(128), nullable=True)
    detected_profile_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    unlocked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    payment_signature: Mapped[str | None] = mapped_column(Text, nullable=True)

    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    snapshots: Mapped[list[SchemaSnapshot]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"Conversation(id={self.id!r}, status={self.status!r}, "
            f"detected_profile={self.detected_profile!r})"
        )


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uq_messages_conversation_seq"),
        CheckConstraint(
            "role IN ('user', 'assistant', 'system')",
            name="ck_messages_role",
        ),
        CheckConstraint(
            "turn_status IS NULL OR turn_status IN ('processing', 'complete', 'failed')",
            name="ck_messages_turn_status",
        ),
        Index(
            "uq_messages_conversation_client_message_id",
            "conversation_id",
            "client_message_id",
            unique=True,
            postgresql_where=("client_message_id IS NOT NULL"),
        ),
        Index("ix_messages_conversation_id", "conversation_id"),
        Index("ix_messages_client_message_id", "client_message_id"),
        {"schema": "public"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("public.conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    seq: Mapped[int] = mapped_column(nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    client_message_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    turn_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    meta: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")

    def __repr__(self) -> str:
        return (
            f"Message(id={self.id!r}, conversation_id={self.conversation_id!r}, "
            f"seq={self.seq!r}, role={self.role!r}, turn_status={self.turn_status!r})"
        )


class SearchCache(Base):
    """Postgres-backed cache for ``search_sub_metric`` tool calls.

    The search subagent (see ``venturescope.search``) issues many web lookups
    per field; without caching, transient process restarts and similar
    queries across conversations would re-pay the full ADK + map-reduce cost.

    ``cache_key`` is ``sha256(query|measurement_spec|location|currency)``
    hexdigest. The agent's outer-loop *plan* is not cached — only individual
    sub-lookups, so two conversations that arrive at the same sub-query
    share results regardless of how the agent decomposed the metric.

    ``evidence_json = NULL`` is a *negative* cache entry (we looked, found
    nothing). It is honored on read so the agent does not re-attempt
    hopeless queries within the TTL window.
    """

    __tablename__ = "search_cache"
    __table_args__ = (
        Index("ix_search_cache_created_at", "created_at"),
        {"schema": "public"},
    )

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    measurement_spec: Mapped[str | None] = mapped_column(Text, nullable=True)
    location: Mapped[str] = mapped_column(String(128), nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False)
    evidence_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:
        return (
            f"SearchCache(cache_key={self.cache_key!r}, query={self.query!r}, "
            f"hit={'yes' if self.evidence_json is not None else 'negative'})"
        )


class SchemaSnapshot(Base):
    __tablename__ = "schema_snapshots"
    __table_args__ = (
        Index("ix_schema_snapshots_conversation_id", "conversation_id"),
        {"schema": "public"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("public.conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("public.messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    business_schema: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    conversation: Mapped[Conversation] = relationship(back_populates="snapshots")

    def __repr__(self) -> str:
        return (
            f"SchemaSnapshot(id={self.id!r}, conversation_id={self.conversation_id!r}, "
            f"message_id={self.message_id!r})"
        )


class PaywallPayment(Base):
    """Solana USDC paywall intent + verification record.

    One row per payment intent. ``reference_pubkey`` is the ephemeral
    Solana Pay reference key that identifies which on-chain transaction
    satisfies this intent; it is globally unique.

    ``payment_signature`` is populated only after a transaction has been
    verified against this intent and is enforced UNIQUE *only when not
    NULL* by a partial index, so that many pending intents can coexist
    with NULL signatures while still preventing the same signature from
    unlocking two conversations.

    ``conversation_id`` is nullable with ``ON DELETE SET NULL`` so that
    confirmed payments survive their parent conversation being deleted
    (they transition to status ``orphaned`` in the application layer).
    """

    __tablename__ = "paywall_payments"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'confirmed', 'failed', 'expired', 'orphaned')",
            name="ck_paywall_payments_status",
        ),
        Index(
            "ix_paywall_payments_reference_pubkey",
            "reference_pubkey",
            unique=True,
        ),
        Index(
            "ix_paywall_payments_signature",
            "payment_signature",
            unique=True,
            postgresql_where=("payment_signature IS NOT NULL"),
        ),
        Index("ix_paywall_payments_conversation_id", "conversation_id"),
        {"schema": "public"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("public.conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    reference_pubkey: Mapped[str] = mapped_column(String(64), nullable=False)
    merchant_pubkey: Mapped[str] = mapped_column(String(64), nullable=False)
    usdc_mint: Mapped[str] = mapped_column(String(64), nullable=False)
    amount_atomic: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="pending",
        server_default="pending",
    )
    payment_signature: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    def __repr__(self) -> str:
        return (
            f"PaywallPayment(id={self.id!r}, conversation_id={self.conversation_id!r}, "
            f"status={self.status!r})"
        )
