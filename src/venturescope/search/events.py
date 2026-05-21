"""Progress events emitted during ``search_field`` and the planner subgraph.

The planner passes its own ``_emit`` callback through ``search_field(on_event=...)``;
this module defines the shared :class:`ResearchEvent` payload and a tiny
``emit()`` helper that forwards events without ever propagating exceptions.

Why structured: the UI needs to group events into per-parameter research
cards (param → value → link → note) and accumulate accepted findings into a
sidebar. A flat ``list[str]`` is too lossy to recover those fields. Every
event still carries ``text`` for backward-compatible bullet-list rendering of
legacy persisted messages.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EventKind = Literal[
    "plan_step",
    "decision",
    "user_answer",
    "search_start",
    "sub_search",
    "compute",
    "search_finish",
    "calc_start",
    "accepted",
    "rejected",
    "provenance",
    "turn_finished",
    "reflect",
    "info",
]


class ResearchEvent(BaseModel):
    """One observable step in the planner/search pipeline.

    ``text`` is always populated — it's the single-line rendering used as
    fallback (legacy bullet list) and as the inline status label. The other
    fields are populated when the emission site knows them; ``field`` is the
    unifying key that lets the UI group consecutive events into a research
    card.
    """

    model_config = ConfigDict(extra="ignore")

    kind: EventKind
    text: str
    field: str | None = None
    field_label: str | None = None
    step: int | None = None
    action: str | None = None
    query: str | None = None
    value: float | int | None = None
    unit: str | None = None
    confidence: str | None = None
    source_url: str | None = None
    domain: str | None = None
    note: str | None = None
    target_component: str | None = None
    rejected_reason: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


EventCallback = Callable[[ResearchEvent], None]


def emit(callback: EventCallback | None, event: ResearchEvent) -> None:
    """Forward ``event`` to ``callback`` if one was provided.

    Silently swallows callback errors — search must never crash because an
    observer raised.
    """
    if callback is None:
        return
    try:
        callback(event)
    except Exception:  # noqa: BLE001 — emitters must never propagate
        pass


__all__ = ["EventCallback", "ResearchEvent", "emit"]
