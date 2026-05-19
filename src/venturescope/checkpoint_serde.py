"""Shared LangGraph checkpoint serializer with our msgpack allowlist.

Both the Postgres-backed conversation checkpointer and the in-memory planner
saver (used by ``planner.compile_graph``) deserialize the same custom Pydantic
types. Without an explicit allowlist LangGraph emits an "unregistered type"
warning per type per conversation; with strict mode it would block them.
This module is the single source of truth for that allowlist.
"""

from __future__ import annotations

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

MSGPACK_ALLOWLIST: list[tuple[str, str]] = [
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
    ("venturescope.schema.base", "SourceType"),
    ("venturescope.contracts.parameters", "ParameterStatus"),
    ("venturescope.contracts.parameters", "SourceType"),
    ("venturescope.contracts.computed_subscription", "CalculatorRunStatus"),
    ("venturescope.contracts.field_docs", "ContributingSource"),
]


def build_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=MSGPACK_ALLOWLIST)


__all__ = ["MSGPACK_ALLOWLIST", "build_serializer"]
