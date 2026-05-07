"""Alembic migration environment (sync).

Alembic manages only objects in the ``public`` schema; the ``langgraph``
schema is reserved for the LangGraph ``PostgresSaver`` checkpointer and is
explicitly excluded from autogenerate via ``include_object``.
"""

from __future__ import annotations

from venturescope.observability.logging import configure_logging
from typing import Any

from sqlalchemy import engine_from_config, pool
from sqlalchemy.engine import Connection

from alembic import context
from alembic.operations.ops import (
    CreateForeignKeyOp,
    DropConstraintOp,
    ModifyTableOps,
)
from venturescope.config import get_settings
from venturescope.db.models import Base

config = context.config

_settings = get_settings()
config.set_main_option("sqlalchemy.url", _settings.database_url)

# Do not call ``logging.config.fileConfig`` here: alembic.ini's
# ``[handler_console]`` would install a stdlib ``StreamHandler`` on root and
# duplicate every record next to the facade's ``InterceptHandler`` -> Loguru
# sink. The observability facade is the single logging configuration owner.

target_metadata = Base.metadata


def include_object(
    object_: Any,
    name: str | None,
    type_: str,
    reflected: bool,
    compare_to: Any,
) -> bool:
    """Ignore anything not in the ``public`` schema.

    Prevents Alembic autogenerate from touching objects owned by the
    LangGraph checkpointer (schema ``langgraph``) or its own versioning.
    """
    schema = getattr(object_, "schema", None)
    if type_ == "schema":
        return name == "public"
    if type_ == "table" and name == "alembic_version":
        return False
    if schema is not None and schema != "public":
        return False
    return True


def _fk_signature(op_obj: Any) -> tuple[Any, ...] | None:
    """Stable identity for a foreign-key op used to detect no-op drift.

    Alembic's autogenerate sometimes reports a reflected FK's source table
    without the ``public`` schema qualifier while the metadata version has it,
    producing phantom drop/create pairs for logically identical FKs. We
    normalise source/referent schemas to detect such pairs.
    """
    fk: CreateForeignKeyOp | None = None
    if isinstance(op_obj, CreateForeignKeyOp):
        fk = op_obj
    elif isinstance(op_obj, DropConstraintOp) and op_obj.constraint_type == "foreignkey":
        reverse = getattr(op_obj, "_reverse", None)
        if isinstance(reverse, CreateForeignKeyOp):
            fk = reverse
    if fk is None:
        return None
    return (
        (fk.kw.get("source_schema") or "public"),
        fk.source_table,
        fk.referent_table,
        (fk.kw.get("referent_schema") or "public"),
        tuple(fk.local_cols or ()),
        tuple(fk.remote_cols or ()),
    )


def process_revision_directives(context_, revision, directives):
    """Strip phantom FK drop+recreate pairs emitted by autogenerate.

    See ``_fk_signature`` for background on the alembic quirk this works
    around.
    """
    if not directives:
        return
    script = directives[0]
    for upgrade_ops in (script.upgrade_ops, script.downgrade_ops):
        if upgrade_ops is None:
            continue
        new_ops = []
        for op_obj in upgrade_ops.ops:
            if isinstance(op_obj, ModifyTableOps):
                filtered = _filter_modify_table_ops(op_obj)
                if filtered.ops:
                    new_ops.append(filtered)
            else:
                new_ops.append(op_obj)
        upgrade_ops.ops = new_ops


def _filter_modify_table_ops(mt_ops: ModifyTableOps) -> ModifyTableOps:
    drop_sigs: dict[tuple[Any, ...], int] = {}
    create_sigs: dict[tuple[Any, ...], int] = {}
    for idx, inner in enumerate(mt_ops.ops):
        sig = _fk_signature(inner)
        if sig is None:
            continue
        if isinstance(inner, DropConstraintOp):
            drop_sigs[sig] = idx
        elif isinstance(inner, CreateForeignKeyOp):
            create_sigs[sig] = idx
    skip: set[int] = set()
    for sig, drop_idx in drop_sigs.items():
        if sig in create_sigs:
            skip.add(drop_idx)
            skip.add(create_sigs[sig])
    mt_ops.ops = [op for i, op in enumerate(mt_ops.ops) if i not in skip]
    return mt_ops


def run_migrations_offline() -> None:
    configure_logging(_settings)
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_schemas=False,
        include_object=include_object,
        process_revision_directives=process_revision_directives,
        version_table_schema="public",
    )

    with context.begin_transaction():
        context.run_migrations()


def _do_run_migrations(connection: Connection) -> None:
    configure_logging(_settings)
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_schemas=False,
        include_object=include_object,
        process_revision_directives=process_revision_directives,
        version_table_schema="public",
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        _do_run_migrations(connection)


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
