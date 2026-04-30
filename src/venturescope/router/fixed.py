"""Fixed router implementation."""

from __future__ import annotations

from venturescope.schema.profiles import load_profile

from .protocol import RoutingResult


class FixedRouter:
    def __init__(self, profile_name: str) -> None:
        self.profile_name: str = profile_name

    def classify(self, idea_text: str) -> RoutingResult:
        profile: dict[str, object] = load_profile(self.profile_name)
        return RoutingResult(
            profile_name=self.profile_name,
            confidence=1.0,
            rationale=f"fixed router selected {self.profile_name}",
            raw=profile,
        )
