"""LangGraph PostgresSaver checkpointer pool and setup helpers.

The checkpointer owns its own Postgres schema (``settings.langgraph_schema``)
and is kept strictly separate from the Alembic-managed ``public`` schema.
Schema isolation is enforced at the connection level via ``search_path``.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import Connection, sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from venturescope.config import Settings

CheckpointerConnection = Connection[dict[str, Any]]
CheckpointerPool = ConnectionPool[CheckpointerConnection]


def _to_libpq_dsn(database_url: str) -> str:
    prefix = "postgresql+psycopg://"
    if database_url.startswith(prefix):
        return "postgresql://" + database_url[len(prefix) :]
    return database_url


def build_checkpointer_pool(settings: Settings) -> CheckpointerPool:  # type: ignore[valid-type]
    dsn = _to_libpq_dsn(settings.database_url)
    schema = settings.langgraph_schema

    def _configure(conn: CheckpointerConnection) -> None:  # type: ignore[valid-type]
        conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))  # type: ignore[attr-defined]

    pool: CheckpointerPool = ConnectionPool(  # type: ignore[valid-type]
        conninfo=dsn,
        min_size=1,
        max_size=10,
        max_idle=300.0,
        max_lifetime=3600.0,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
        },
        configure=_configure,
        open=False,
    )
    pool.open()  # type: ignore[attr-defined]
    pool.wait()  # type: ignore[attr-defined]
    return pool


def ensure_schema(pool: CheckpointerPool, schema_name: str) -> None:  # type: ignore[valid-type]
    with pool.connection() as conn:  # type: ignore[attr-defined]
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema_name)))


def build_checkpointer(pool: CheckpointerPool) -> PostgresSaver:  # type: ignore[valid-type]
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("venturescope.conversation.router_adapter", "RouterAdapterSession"),
            ("venturescope.conversation.router_adapter", "RoutingResult"),
            ("venturescope.router.models", "QuestionKind"),
            ("venturescope.router.models", "RouterResolution"),
            ("venturescope.planner.schema", "BusinessIdea"),
            ("venturescope.planner.schema", "FieldEvidence"),
            ("venturescope.planner.schema", "PlannerDecision"),
            ("venturescope.planner.schema", "Attempt"),
            ("venturescope.planner.schema", "SearchHit"),
            ("venturescope.planner.schema", "SearchResult"),
            ("venturescope.planner.schema", "PlannerState"),
            ("venturescope.schema.base", "ParameterStatus"),
            ("venturescope.contracts.parameters", "ParameterStatus"),
            ("venturescope.contracts.parameters", "SourceType"),
            ("venturescope.contracts.computed_subscription", "CalculatorRunStatus"),
        ]
    )
    return PostgresSaver(pool, serde=serde)


def setup_checkpointer(pool: CheckpointerPool, schema_name: str) -> None:  # type: ignore[valid-type]
    ensure_schema(pool, schema_name)
    saver = build_checkpointer(pool)
    saver.setup()
