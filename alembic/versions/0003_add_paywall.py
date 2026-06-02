"""add_paywall

Revision ID: 0003_add_paywall
Revises: 0002_search_cache
Create Date: 2026-05-29 17:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op  # type: ignore[attr-defined]

revision: str = "0003_add_paywall"
down_revision: str | Sequence[str] | None = "0002_search_cache"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "paywall_payments",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("conversation_id", sa.UUID(), nullable=True),
        sa.Column("reference_pubkey", sa.String(length=64), nullable=False),
        sa.Column("merchant_pubkey", sa.String(length=64), nullable=False),
        sa.Column("usdc_mint", sa.String(length=64), nullable=False),
        sa.Column("amount_atomic", sa.BigInteger(), nullable=False),
        sa.Column(
            "status",
            sa.String(length=16),
            server_default="pending",
            nullable=False,
        ),
        sa.Column("payment_signature", sa.String(length=128), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'confirmed', 'failed', 'expired', 'orphaned')",
            name="ck_paywall_payments_status",
        ),
        sa.PrimaryKeyConstraint("id"),
        schema="public",
    )
    op.create_foreign_key(
        "fk_paywall_payments_conversation_id_conversations",
        "paywall_payments",
        "conversations",
        ["conversation_id"],
        ["id"],
        source_schema="public",
        referent_schema="public",
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_paywall_payments_reference_pubkey",
        "paywall_payments",
        ["reference_pubkey"],
        unique=True,
        schema="public",
    )
    op.create_index(
        "ix_paywall_payments_signature",
        "paywall_payments",
        ["payment_signature"],
        unique=True,
        schema="public",
        postgresql_where=sa.text("payment_signature IS NOT NULL"),
    )
    op.create_index(
        "ix_paywall_payments_conversation_id",
        "paywall_payments",
        ["conversation_id"],
        unique=False,
        schema="public",
    )

    op.add_column(
        "conversations",
        sa.Column("unlocked_at", sa.DateTime(timezone=True), nullable=True),
        schema="public",
    )
    op.add_column(
        "conversations",
        sa.Column("payment_signature", sa.Text(), nullable=True),
        schema="public",
    )


def downgrade() -> None:
    op.drop_column("conversations", "payment_signature", schema="public")
    op.drop_column("conversations", "unlocked_at", schema="public")

    op.drop_index(
        "ix_paywall_payments_conversation_id",
        table_name="paywall_payments",
        schema="public",
    )
    op.drop_index(
        "ix_paywall_payments_signature",
        table_name="paywall_payments",
        schema="public",
        postgresql_where=sa.text("payment_signature IS NOT NULL"),
    )
    op.drop_index(
        "ix_paywall_payments_reference_pubkey",
        table_name="paywall_payments",
        schema="public",
    )
    op.drop_constraint(
        "fk_paywall_payments_conversation_id_conversations",
        "paywall_payments",
        schema="public",
        type_="foreignkey",
    )
    op.drop_table("paywall_payments", schema="public")
