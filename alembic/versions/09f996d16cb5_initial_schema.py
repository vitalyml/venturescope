"""initial_schema

Revision ID: 09f996d16cb5
Revises:
Create Date: 2026-04-24 23:06:47.126769

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "09f996d16cb5"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("status", sa.String(length=32), server_default="active", nullable=False),
        sa.Column("title", sa.String(length=80), nullable=True),
        sa.Column("detected_profile", sa.String(length=128), nullable=True),
        sa.Column("detected_profile_confidence", sa.Float(), nullable=True),
        sa.CheckConstraint(
            "status IN ('active', 'finalized', 'failed')", name="ck_conversations_status"
        ),
        sa.PrimaryKeyConstraint("id"),
        schema="public",
    )
    op.create_table(
        "messages",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("conversation_id", sa.UUID(), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("client_message_id", sa.String(length=128), nullable=True),
        sa.Column("turn_status", sa.String(length=32), nullable=True),
        sa.Column("meta", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.CheckConstraint("role IN ('user', 'assistant', 'system')", name="ck_messages_role"),
        sa.CheckConstraint(
            "turn_status IS NULL OR turn_status IN ('processing', 'complete', 'failed')",
            name="ck_messages_turn_status",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("conversation_id", "seq", name="uq_messages_conversation_seq"),
        schema="public",
    )
    op.create_foreign_key(
        "fk_messages_conversation_id_conversations",
        "messages",
        "conversations",
        ["conversation_id"],
        ["id"],
        source_schema="public",
        referent_schema="public",
        ondelete="CASCADE",
    )
    op.create_index(
        "ix_messages_client_message_id",
        "messages",
        ["client_message_id"],
        unique=False,
        schema="public",
    )
    op.create_index(
        "ix_messages_conversation_id",
        "messages",
        ["conversation_id"],
        unique=False,
        schema="public",
    )
    op.create_index(
        "uq_messages_conversation_client_message_id",
        "messages",
        ["conversation_id", "client_message_id"],
        unique=True,
        schema="public",
        postgresql_where="client_message_id IS NOT NULL",
    )
    op.create_table(
        "schema_snapshots",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("conversation_id", sa.UUID(), nullable=False),
        sa.Column("message_id", sa.UUID(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("business_schema", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        schema="public",
    )
    op.create_foreign_key(
        "fk_schema_snapshots_conversation_id_conversations",
        "schema_snapshots",
        "conversations",
        ["conversation_id"],
        ["id"],
        source_schema="public",
        referent_schema="public",
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_schema_snapshots_message_id_messages",
        "schema_snapshots",
        "messages",
        ["message_id"],
        ["id"],
        source_schema="public",
        referent_schema="public",
        ondelete="CASCADE",
    )
    op.create_index(
        "ix_schema_snapshots_conversation_id",
        "schema_snapshots",
        ["conversation_id"],
        unique=False,
        schema="public",
    )


def downgrade() -> None:
    op.drop_index(
        "ix_schema_snapshots_conversation_id", table_name="schema_snapshots", schema="public"
    )
    op.drop_constraint(
        "fk_schema_snapshots_message_id_messages",
        "schema_snapshots",
        schema="public",
        type_="foreignkey",
    )
    op.drop_constraint(
        "fk_schema_snapshots_conversation_id_conversations",
        "schema_snapshots",
        schema="public",
        type_="foreignkey",
    )
    op.drop_table("schema_snapshots", schema="public")
    op.drop_index(
        "uq_messages_conversation_client_message_id",
        table_name="messages",
        schema="public",
        postgresql_where="client_message_id IS NOT NULL",
    )
    op.drop_index("ix_messages_conversation_id", table_name="messages", schema="public")
    op.drop_index("ix_messages_client_message_id", table_name="messages", schema="public")
    op.drop_constraint(
        "fk_messages_conversation_id_conversations", "messages", schema="public", type_="foreignkey"
    )
    op.drop_table("messages", schema="public")
    op.drop_table("conversations", schema="public")
