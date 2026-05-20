"""Typed business profile contracts and legacy JSON loading."""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from venturescope.contracts.parameters import SourceType


class FieldImpact(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class FieldPolicy(BaseModel):
    impact: FieldImpact | None = None
    preferred_sources: list[SourceType] = Field(default_factory=list)
    fallback_sources: list[SourceType] = Field(default_factory=list)
    allowed_completion_sources: list[SourceType] = Field(default_factory=list)
    min_confidence_for_completion: float | None = None
    allow_estimate_for_completion: bool | None = None
    supported_units: list[str] = Field(default_factory=list)

    @field_validator("min_confidence_for_completion")
    @classmethod
    def validate_min_confidence(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError("min_confidence_for_completion must be between 0.0 and 1.0")
        return value


AcquisitionMode = Literal[
    "direct",
    "component_sum",
    "percent_of_reference_plus_sum",
    "weighted_average",
]

ComponentValueKind = Literal["money", "percent", "number"]

DEFAULT_SOURCE_PREFERENCE: tuple[SourceType, ...] = (SourceType.WEB, SourceType.USER)


class AcquisitionComponent(BaseModel):
    key: str
    label: str
    source_preference: list[SourceType] | None = None
    unit: str | None = None
    query_template: str | None = None
    question_template: str | None = None
    optional: bool = False
    value_kind: ComponentValueKind = "money"
    weight: float | None = None

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("acquisition component key must not be empty")
        return normalized

    @field_validator("weight")
    @classmethod
    def validate_weight(cls, value: float | None) -> float | None:
        if value is not None and value < 0:
            raise ValueError("component weight must be non-negative")
        return value


class FieldAcquisition(BaseModel):
    mode: AcquisitionMode = "direct"
    components: list[AcquisitionComponent] = Field(default_factory=list)
    source_preference: list[SourceType] | None = None
    reference_path: str | None = None
    output_unit: str | None = None
    allow_direct: bool = False
    show_market_benchmark: bool = False
    """U+ref flag — user-decided field where a market benchmark is still useful.

    When ``True``, ``ask_user_node`` runs a one-shot structured search via the
    search subagent before asking the user, and renders the result as a
    "≈ X UNIT from <source> — tap to confirm" prefill alongside the question.
    Only meaningful for fields that take user input (``source_preference``
    starting with USER); for web-first fields the search-then-ask flow already
    surfaces the same evidence. Replaces the hardcoded
    ``_U_PLUS_REF_FIELDS`` set so each profile can declare its own U+ref subset
    in JSON rather than in Python."""

    @model_validator(mode="after")
    def validate_recipe(self) -> FieldAcquisition:
        if self.mode == "percent_of_reference_plus_sum" and not self.reference_path:
            raise ValueError("percent_of_reference_plus_sum requires reference_path")
        return self

    def effective_source_preference(self, component: AcquisitionComponent) -> list[SourceType]:
        if component.source_preference is not None:
            return component.source_preference
        if self.source_preference is not None:
            return self.source_preference
        return list(DEFAULT_SOURCE_PREFERENCE)


class ProfileSpec(BaseModel):
    name: str
    display_name: str
    description: str
    terminology: dict[str, str] = Field(default_factory=dict)
    required_parameters: list[str] = Field(default_factory=list)
    question_order: list[str] = Field(default_factory=list)
    sanity_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    defaults_hints: dict[str, Any] = Field(default_factory=dict)
    field_policy: dict[str, FieldPolicy] = Field(default_factory=dict)
    field_acquisition: dict[str, FieldAcquisition] = Field(default_factory=dict)
    routing: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def map_legacy_keys(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data

        mapped = dict(data)
        if "required_parameters" not in mapped and "critical_parameters" in mapped:
            mapped["required_parameters"] = mapped["critical_parameters"]
        if "question_order" not in mapped and "suggested_question_order" in mapped:
            mapped["question_order"] = mapped["suggested_question_order"]
        return mapped

    @property
    def active_parameters(self) -> list[str]:
        seen: set[str] = set()
        active: list[str] = []
        for path in [
            *self.required_parameters,
            *self.question_order,
            *self.field_policy.keys(),
        ]:
            if path not in seen:
                active.append(path)
                seen.add(path)
        return active


def profile_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "schema" / "profiles"


def load_profile_spec(name: str, profile_directory: Path | None = None) -> ProfileSpec:
    directory = profile_directory or profile_dir()
    profile_path = directory / f"{name}.json"
    with profile_path.open(encoding="utf-8") as profile_file:
        data = json.load(profile_file)
    return ProfileSpec.model_validate(data)


def load_all_profile_specs(profile_directory: Path | None = None) -> list[ProfileSpec]:
    directory = profile_directory or profile_dir()
    return [
        ProfileSpec.model_validate(json.loads(profile_path.read_text(encoding="utf-8")))
        for profile_path in sorted(directory.glob("*.json"))
    ]


__all__ = [
    "DEFAULT_SOURCE_PREFERENCE",
    "AcquisitionComponent",
    "AcquisitionMode",
    "ComponentValueKind",
    "FieldAcquisition",
    "FieldImpact",
    "FieldPolicy",
    "ProfileSpec",
    "load_all_profile_specs",
    "load_profile_spec",
    "profile_dir",
]
