from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import text

from alembic import command
from alembic.config import Config
from venturescope.db.engine import get_engine

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def alembic_config() -> Config:
    cfg = Config(str(_REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_REPO_ROOT / "alembic"))
    return cfg


def _langgraph_tables() -> list[str]:
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname='langgraph' ORDER BY tablename")
        ).all()
    return [r[0] for r in rows]


def _public_table_exists(name: str) -> bool:
    engine = get_engine()
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT 1 FROM pg_tables WHERE schemaname='public' AND tablename=:t"),
            {"t": name},
        ).first()
    return row is not None


def _column_exists(table: str, column: str) -> bool:
    engine = get_engine()
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_schema='public' AND table_name=:t AND column_name=:c"
            ),
            {"t": table, "c": column},
        ).first()
    return row is not None


def _index_definitions(table: str) -> dict[str, str]:
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT indexname, indexdef FROM pg_indexes "
                "WHERE schemaname='public' AND tablename=:t"
            ),
            {"t": table},
        ).all()
    return {r[0]: r[1] for r in rows}


def test_migration_round_trip(alembic_config: Config) -> None:
    command.upgrade(alembic_config, "head")
    assert _public_table_exists("paywall_payments")
    assert _column_exists("conversations", "unlocked_at")
    assert _column_exists("conversations", "payment_signature")

    indexes = _index_definitions("paywall_payments")
    assert "ix_paywall_payments_reference_pubkey" in indexes
    assert "UNIQUE" in indexes["ix_paywall_payments_reference_pubkey"].upper()
    assert "ix_paywall_payments_signature" in indexes
    sig_def = indexes["ix_paywall_payments_signature"].upper()
    assert "UNIQUE" in sig_def
    assert "WHERE" in sig_def
    assert "PAYMENT_SIGNATURE IS NOT NULL" in sig_def

    langgraph_before = _langgraph_tables()

    command.downgrade(alembic_config, "-1")
    assert not _public_table_exists("paywall_payments")
    assert not _column_exists("conversations", "unlocked_at")
    assert not _column_exists("conversations", "payment_signature")

    command.upgrade(alembic_config, "head")
    assert _public_table_exists("paywall_payments")
    assert _column_exists("conversations", "unlocked_at")
    assert _column_exists("conversations", "payment_signature")

    langgraph_after = _langgraph_tables()
    assert langgraph_before == langgraph_after


def test_langgraph_schema_untouched_by_paywall_migration(
    alembic_config: Config,
) -> None:
    command.upgrade(alembic_config, "head")
    before = _langgraph_tables()
    command.downgrade(alembic_config, "-1")
    assert _langgraph_tables() == before
    command.upgrade(alembic_config, "head")
    assert _langgraph_tables() == before
