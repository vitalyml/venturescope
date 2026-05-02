"""Profile loading and dynamic classifier labels."""

from __future__ import annotations

import json
import string
from pathlib import Path

from pydantic import BaseModel, Field

from venturescope.router.config import GENERIC_PROFILE_NAME


class RouterProfileRouting(BaseModel):
    positive_signals: list[str] = Field(default_factory=list)
    negative_signals: list[str] = Field(default_factory=list)
    required_evidence: list[str] = Field(default_factory=list)
    insufficient_evidence_examples: list[str] = Field(default_factory=list)
    default_clarifying_question: str = ""


class RouterProfile(BaseModel):
    name: str
    display_name: str
    description: str
    terminology: dict[str, str] = Field(default_factory=dict)
    routing: RouterProfileRouting = Field(default_factory=RouterProfileRouting)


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
    return "\n\n".join(_profile_context_block(profile) for profile in profiles)


def _profile_context_block(profile: RouterProfile) -> str:
    lines = [
        f"- name: {profile.name}",
        f"  display_name: {profile.display_name}",
        f"  description: {profile.description}",
        f"  terminology_weak_clues: {_render_mapping(profile.terminology)}",
        f"  positive_signals: {_render_list(profile.routing.positive_signals)}",
        f"  negative_signals: {_render_list(profile.routing.negative_signals)}",
        f"  required_evidence: {_render_list(profile.routing.required_evidence)}",
    ]
    return "\n".join(lines)


def _render_list(values: list[str]) -> str:
    if not values:
        return "none"
    return "; ".join(values)


def _render_mapping(values: dict[str, str]) -> str:
    if not values:
        return "none"
    return "; ".join(f"{key}={value}" for key, value in values.items())
