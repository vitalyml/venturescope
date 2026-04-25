"""Router factory."""

from __future__ import annotations

from typing import Protocol

from venturescope.schema.profiles import load_profile

from .fixed import FixedRouter
from .protocol import RouterProtocol
from .stub import StubRouter


class _RouterSettings(Protocol):
    router_spec: str


def build_router(settings: _RouterSettings) -> RouterProtocol:
    spec = settings.router_spec.strip()
    if spec == "stub":
        return StubRouter()

    prefix = "fixed:"
    if spec.startswith(prefix):
        profile_name = spec.removeprefix(prefix).strip()
        if not profile_name:
            raise ValueError("fixed router requires a profile name")

        _ = load_profile(profile_name)
        return FixedRouter(profile_name)

    raise ValueError(f"unknown router spec: {spec}")
