"""Search subagent — extracts evidence for a single business field.

Public entrypoint: :func:`search_field`. See ``docs/search-integration/plan.md``
for the full architecture and ``contracts/field_docs.py`` for the field
semantics the agent looks up.

This module must NOT import from ``venturescope.planner.*`` — the
planner depends on search, not vice versa.
"""

from __future__ import annotations

from venturescope.search.public import search_field
from venturescope.search.schema import SearchBudget, SearchTelemetry

__all__ = [
    "SearchBudget",
    "SearchTelemetry",
    "search_field",
]
