"""Progress events emitted during a ``search_field`` call.

The planner passes its own ``_emit_event`` callback through
``search_field(on_event=...)``; this module wraps that callback so the
agent and sub-search code can emit short user-facing strings without
caring whether anyone is listening.
"""

from __future__ import annotations

from collections.abc import Callable

EventCallback = Callable[[str], None]


def emit(callback: EventCallback | None, message: str) -> None:
    """Forward ``message`` to ``callback`` if one was provided.

    Silently swallows callback errors — search must never crash because
    an observer raised. The planner side handles UI re-rendering on its
    own.
    """
    if callback is None:
        return
    try:
        callback(message)
    except Exception:  # noqa: BLE001 — emitters must never propagate
        pass


__all__ = ["EventCallback", "emit"]
