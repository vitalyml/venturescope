"""Router protocol and result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RoutingResult:
    profile_name: str
    confidence: float
    rationale: str
    raw: dict[str, object]


class RouterProtocol(Protocol):
    def classify(self, idea_text: str) -> RoutingResult:
        """Select a domain profile from an idea description."""
        ...
