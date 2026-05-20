"""One-off operator script: wipe specific BusinessDocument fields from a
conversation so the planner re-searches them with the current prompts and
context (e.g. business_tier).

Usage:
    poetry run python scripts/reset_conversation_fields.py <conversation_id> \
        <field_path_1> [<field_path_2> ...]

For each field path (e.g. ``core.opex_marketing_monthly``,
``core.capex_initial``), the script:

1. Resets the leaf to an empty Parameter on both the planner-subgraph state
   (``state.schema``) and the outer-graph state (``state.prior_schema``).
2. Drops every Attempt keyed by that path (including ``<path>#<component>``)
   so the planner does not think it already exhausted retries.
3. Removes the dynamic decomposition for that path so component recipes are
   re-generated against the fresh context.

The script does NOT touch SQL SchemaSnapshots — those are append-only
history; the live state lives in the LangGraph Postgres checkpointer.
"""

from __future__ import annotations

import sys
from typing import Any
from uuid import UUID

from venturescope.config import get_settings
from venturescope.conversation.checkpointer import (
    build_checkpointer,
    build_checkpointer_pool,
)
from venturescope.conversation.graph import build_graph
from venturescope.conversation.router_adapter import SchemaDialogRouter
from venturescope.llm.factory import build_llm
from venturescope.planner import planner_thread_id
from venturescope.planner.agent import build_planner_graph


def _empty_parameter() -> dict[str, Any]:
    return {
        "value": None,
        "unit": None,
        "currency": None,
        "source": None,
        "source_ref": None,
        "source_refs": [],
        "confidence": None,
        "status": "MISSING",
        "notes": None,
        "components": [],
        "aggregation": None,
        "components_aggregation_valid": None,
    }


def _walk_and_reset(schema: dict[str, Any], path: str) -> bool:
    """Set the leaf at ``path`` to MISSING. Returns True if the path was found."""
    parts = path.split(".")
    node: Any = schema
    for segment in parts[:-1]:
        if "[" in segment:
            name, _, rest = segment.partition("[")
            idx = int(rest.rstrip("]"))
            if not isinstance(node, dict) or name not in node:
                return False
            node = node[name]
            if not isinstance(node, list) or idx >= len(node):
                return False
            node = node[idx]
        else:
            if not isinstance(node, dict) or segment not in node:
                return False
            node = node[segment]
    leaf = parts[-1]
    if not isinstance(node, dict):
        return False
    node[leaf] = _empty_parameter()
    return True


def _drop_attempts(attempts: dict[str, list], path: str) -> int:
    keys = [k for k in list(attempts.keys()) if k == path or k.startswith(f"{path}#")]
    for k in keys:
        attempts.pop(k, None)
    return len(keys)


def _drop_decomposition(decomps: dict[str, list], path: str) -> bool:
    return decomps.pop(path, None) is not None


def reset_planner(graph: Any, conversation_id: UUID, field_paths: list[str]) -> None:
    config = {"configurable": {"thread_id": planner_thread_id(conversation_id)}}
    snapshot = graph.get_state(config=config)
    if snapshot is None or not snapshot.values:
        print(f"[planner] no state for {conversation_id} — skipping")
        return
    values = dict(snapshot.values)
    schema = dict(values.get("schema") or {})
    attempts = dict(values.get("attempts") or {})
    decomps = dict(values.get("dynamic_decompositions") or {})

    for path in field_paths:
        if _walk_and_reset(schema, path):
            print(f"[planner] schema reset: {path}")
        else:
            print(f"[planner] schema path not found: {path}")
        dropped = _drop_attempts(attempts, path)
        if dropped:
            print(f"[planner] attempts dropped for {path}: {dropped}")
        if _drop_decomposition(decomps, path):
            print(f"[planner] decomposition cleared: {path}")

    graph.update_state(
        config,
        {"schema": schema, "attempts": attempts, "dynamic_decompositions": decomps},
    )
    print("[planner] state written back")


def reset_outer(graph: Any, conversation_id: UUID, field_paths: list[str]) -> None:
    config = {"configurable": {"thread_id": str(conversation_id)}}
    snapshot = graph.get_state(config=config)
    if snapshot is None or not snapshot.values:
        print(f"[outer] no state for {conversation_id} — skipping")
        return
    values = dict(snapshot.values)
    prior_schema = dict(values.get("prior_schema") or {})
    new_schema_raw = values.get("new_schema")
    new_schema: dict[str, Any] | None = (
        dict(new_schema_raw) if isinstance(new_schema_raw, dict) else None
    )

    for path in field_paths:
        if _walk_and_reset(prior_schema, path):
            print(f"[outer] prior_schema reset: {path}")
        if isinstance(new_schema, dict) and _walk_and_reset(new_schema, path):
            print(f"[outer] new_schema reset: {path}")

    update: dict[str, Any] = {"prior_schema": prior_schema}
    if new_schema is not None:
        update["new_schema"] = new_schema
    graph.update_state(config, update)
    print("[outer] state written back")


def main(conv_id_str: str, field_paths: list[str]) -> None:
    conversation_id = UUID(conv_id_str)
    settings = get_settings()

    pool = build_checkpointer_pool(settings)
    try:
        saver = build_checkpointer(pool)
        llm = build_llm(settings)

        outer_graph = build_graph(SchemaDialogRouter(), saver, llm=llm)
        planner_graph = build_planner_graph(saver)

        reset_planner(planner_graph, conversation_id, field_paths)
        reset_outer(outer_graph, conversation_id, field_paths)
    finally:
        pool.close()  # type: ignore[attr-defined]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2:])
