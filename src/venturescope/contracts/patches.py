"""Pure patch application for BusinessDocument contracts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from venturescope.contracts.business import BusinessDocument
from venturescope.contracts.calculation_context import CalculationContext
from venturescope.contracts.computed import ComputedMetrics
from venturescope.contracts.computed_subscription import SubscriptionRecurringComputed
from venturescope.contracts.customer_dynamics import CustomerDynamics
from venturescope.contracts.ownership import (
    SchemaActor,
    actor_can_write,
    affects_input_revision,
)
from venturescope.contracts.parameters import Parameter
from venturescope.contracts.profiles import ProfileSpec

_PATH_SEGMENT_RE = re.compile(r"^(?P<name>[a-zA-Z_]\w*)(?:\[(?P<index>\d+)\])?$")


class FieldPatch(BaseModel):
    path: str
    payload: Any


class BusinessSchemaPatch(BaseModel):
    actor: SchemaActor
    changes: list[FieldPatch] = Field(default_factory=list)
    reason: str | None = None


class SchemaPatchResult(BaseModel):
    new_document: BusinessDocument
    changed_paths: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    rejected_reason: str | None = None
    actor: SchemaActor

    @property
    def accepted(self) -> bool:
        return self.rejected_reason is None


def apply_schema_patch(
    document: BusinessDocument | Mapping[str, Any],
    patch: BusinessSchemaPatch | Mapping[str, Any],
    profile: ProfileSpec | Mapping[str, Any] | None = None,
) -> SchemaPatchResult:
    original = _coerce_document(document)
    patch_model = _coerce_patch(patch)
    _coerce_profile(profile)

    for change in patch_model.changes:
        if not actor_can_write(patch_model.actor, change.path):
            return _rejected(
                original,
                patch_model.actor,
                f"actor {patch_model.actor.value} cannot write path {change.path!r}",
            )

    working = original.model_copy(deep=True)
    try:
        for change in patch_model.changes:
            _set_path(working, change.path, change.payload)

        if patch_model.changes:
            working.schema_revision = original.schema_revision + 1
            if any(affects_input_revision(change.path) for change in patch_model.changes):
                working.input_revision = original.input_revision + 1

        validated = BusinessDocument.model_validate(working.model_dump(mode="python"))
    except (TypeError, ValueError, ValidationError, IndexError, AttributeError) as exc:
        return _rejected(original, patch_model.actor, str(exc))

    return SchemaPatchResult(
        new_document=validated,
        changed_paths=[change.path for change in patch_model.changes],
        actor=patch_model.actor,
    )


def _coerce_document(document: BusinessDocument | Mapping[str, Any]) -> BusinessDocument:
    if isinstance(document, BusinessDocument):
        return document
    return BusinessDocument.model_validate(document)


def _coerce_patch(patch: BusinessSchemaPatch | Mapping[str, Any]) -> BusinessSchemaPatch:
    if isinstance(patch, BusinessSchemaPatch):
        return patch
    return BusinessSchemaPatch.model_validate(patch)


def _coerce_profile(profile: ProfileSpec | Mapping[str, Any] | None) -> ProfileSpec | None:
    if profile is None or isinstance(profile, ProfileSpec):
        return profile
    return ProfileSpec.model_validate(profile)


def _rejected(document: BusinessDocument, actor: SchemaActor, reason: str) -> SchemaPatchResult:
    return SchemaPatchResult(
        new_document=document,
        changed_paths=[],
        rejected_reason=reason,
        actor=actor,
    )


def _set_path(document: BusinessDocument, path: str, payload: Any) -> None:
    segments = path.split(".")
    if not segments or any(not segment for segment in segments):
        raise ValueError(f"invalid path: {path!r}")

    parent: Any = document
    for segment in segments[:-1]:
        parent = _get_child(parent, segment, create_missing=True)

    _set_child(parent, segments[-1], payload)


def _get_child(parent: Any, raw_segment: str, *, create_missing: bool) -> Any:
    name, index = _parse_segment(raw_segment)

    if isinstance(parent, BaseModel):
        if not hasattr(parent, name):
            raise ValueError(f"unknown path segment: {name!r}")
        value = getattr(parent, name)
        if value is None and create_missing and name == "computed":
            value = ComputedMetrics()
            setattr(parent, name, value)
        elif value is None and create_missing and name == "customer_dynamics":
            value = CustomerDynamics()
            setattr(parent, name, value)
    elif isinstance(parent, Mapping):
        value = parent[name]
    else:
        raise TypeError(f"cannot traverse through {type(parent).__name__}")

    if index is None:
        if value is None:
            raise ValueError(f"path segment {name!r} is None")
        return value

    if not isinstance(value, list):
        raise TypeError(f"path segment {name!r} is not a list")
    return value[index]


def _set_child(parent: Any, raw_segment: str, payload: Any) -> None:
    name, index = _parse_segment(raw_segment)

    if not isinstance(parent, BaseModel):
        raise TypeError(f"cannot set child on {type(parent).__name__}")
    if not hasattr(parent, name):
        raise ValueError(f"unknown path segment: {name!r}")

    if index is not None:
        value = getattr(parent, name)
        if not isinstance(value, list):
            raise TypeError(f"path segment {name!r} is not a list")
        current = value[index]
        value[index] = _coerce_payload(current, payload, field_name=name)
        return

    current = getattr(parent, name)
    setattr(parent, name, _coerce_payload(current, payload, field_name=name))


def _coerce_payload(current: Any, payload: Any, *, field_name: str) -> Any:
    if isinstance(current, Parameter):
        if isinstance(payload, Parameter):
            return _reset_stale_components_aggregation_validity(current, payload)
        if isinstance(payload, Mapping):
            next_parameter = type(current).model_validate(dict(payload))
            return _reset_stale_components_aggregation_validity(current, next_parameter)
        next_parameter = type(current).model_validate({"value": payload})
        return _reset_stale_components_aggregation_validity(current, next_parameter)

    if field_name == "calculation_context":
        if payload is None or isinstance(payload, CalculationContext):
            return payload
        return CalculationContext.model_validate(payload)

    if field_name == "subscription_recurring":
        if payload is None or isinstance(payload, SubscriptionRecurringComputed):
            return payload
        return SubscriptionRecurringComputed.model_validate(payload)

    if isinstance(current, BaseModel):
        if isinstance(payload, type(current)):
            return payload
        return type(current).model_validate(payload)

    return payload


def _reset_stale_components_aggregation_validity(
    current: Parameter[Any],
    next_parameter: Parameter[Any],
) -> Parameter[Any]:
    if (
        current.components != next_parameter.components
        or current.aggregation != next_parameter.aggregation
    ):
        next_parameter.components_aggregation_valid = None
    return next_parameter


def _parse_segment(raw_segment: str) -> tuple[str, int | None]:
    match = _PATH_SEGMENT_RE.match(raw_segment)
    if match is None:
        raise ValueError(f"unsupported path segment: {raw_segment!r}")

    index_text = match.group("index")
    return match.group("name"), int(index_text) if index_text is not None else None


__all__ = [
    "BusinessSchemaPatch",
    "FieldPatch",
    "SchemaPatchResult",
    "apply_schema_patch",
]
