"""search_cache

Revision ID: 0002_search_cache
Revises: 09f996d16cb5
Create Date: 2026-05-19 17:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op  # type: ignore[attr-defined]

revision: str = "0002_search_cache"
down_revision: str | Sequence[str] | None = "09f996d16cb5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "search_cache",
        sa.Column("cache_key", sa.String(length=64), nullable=False),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("measurement_spec", sa.Text(), nullable=True),
        sa.Column("location", sa.String(length=128), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column(
            "evidence_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("cache_key"),
        schema="public",
    )
    op.create_index(
        "ix_search_cache_created_at",
        "search_cache",
        ["created_at"],
        schema="public",
    )


def downgrade() -> None:
    op.drop_index("ix_search_cache_created_at", table_name="search_cache", schema="public")
    op.drop_table("search_cache", schema="public")
