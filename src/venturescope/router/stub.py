"""Stub router implementation."""

from __future__ import annotations

from .protocol import RoutingResult


class StubRouter:
    def classify(self, idea_text: str) -> RoutingResult:
        return RoutingResult(
            profile_name="generic",
            confidence=0.0,
            rationale="router not implemented yet",
            raw={},
        )
