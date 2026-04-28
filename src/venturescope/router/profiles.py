"""Profile loading and dynamic classifier labels."""

from __future__ import annotations

import json
import string
from pathlib import Path

from pydantic import BaseModel

from venturescope.router.config import GENERIC_PROFILE_NAME


class RouterProfile(BaseModel):
    name: str
    display_name: str
    description: str


def load_router_profiles(profile_dir: Path | None = None) -> list[RouterProfile]:
    if profile_dir is None:
        profile_dir = Path(__file__).resolve().parents[1] / "schema" / "profiles"

    profiles: list[RouterProfile] = []
    for profile_path in sorted(profile_dir.glob("*.json")):
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid router profile JSON: {profile_path}") from exc

        profile = RouterProfile.model_validate(data)
        if profile.name == GENERIC_PROFILE_NAME:
            continue
        profiles.append(profile)
    return profiles


def assign_profile_labels(profiles: list[RouterProfile]) -> dict[str, str]:
    if len(profiles) > len(string.ascii_uppercase):
        raise ValueError("too many router profiles for single-token classifier labels")
    return {
        label: profile.name
        for label, profile in zip(string.ascii_uppercase, profiles, strict=False)
    }


def build_profile_context(profiles: list[RouterProfile]) -> str:
    return "\n".join(
        f"- {profile.name} ({profile.display_name}): {profile.description}" for profile in profiles
    )
