"""Adapter helpers between the planner and BusinessSchema dotted-path leaves.

field_source heuristic:
- core.opex_*, core.capex_*, core.founding_capital -> "either"
- paths containing price_per_unit, variable_cost_per_unit,
  units_per_month_initial, acquisition_cost_per_customer -> "web"
- everything else -> "user"

Profiles override this via ``field_acquisition[path].source_preference``;
the heuristic only fires for paths without an explicit entry.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from venturescope.contracts import (
    BusinessDocument,
    BusinessSchemaPatch,
    FieldPatch,
    ParameterStatus,
    SchemaActor,
    SourceType,
    apply_schema_patch,
)

from .schema import FieldEvidence, FieldSource

_PATH_SEGMENT_RE = re.compile(r"^(?P<name>[a-zA-Z_]\w*)(?:\[(?P<index>\d+)\])?$")

_PLANNER_SKIP_RE = re.compile(r"^revenue_streams\[\d+\]\.name$")


def is_planner_skipped_path(path: str) -> bool:
    """Paths the planner must NEVER ask about or surface to the LLM.

    Currently just the human-readable ``revenue_streams[i].name`` label — the
    calculator does not consume it and asking the user "what would you like to
    call your subscription offering?" is pure UX noise. Centralised here so
    both ``missing_leaves`` (the list of fields needing acquisition) and
    ``_field_sources`` (the source-label table shown to the planner LLM)
    filter consistently.
    """
    return bool(_PLANNER_SKIP_RE.match(path))


_WEB_LEAF_TOKENS: tuple[str, ...] = (
    "price_per_unit",
    "units_per_month_initial",
    "acquisition_cost_per_customer",
)

_MONETARY_LEAF_TOKENS: tuple[str, ...] = (
    "founding_capital",
    "capex_initial",
    "opex_salaries_monthly",
    "opex_rent_utilities_monthly",
    "opex_marketing_monthly",
    "opex_other_monthly",
    "price_per_unit",
    "variable_cost_per_unit",
    "acquisition_cost_per_customer",
)


def _is_parameter_dict(value: Any) -> bool:
    return isinstance(value, dict) and "status" in value and "value" in value


def iter_schema_leaves(
    schema_dict: dict[str, Any],
) -> Iterator[tuple[str, dict[str, Any] | None]]:
    yield from _walk(schema_dict, "")


def _walk(obj: Any, prefix: str) -> Iterator[tuple[str, dict[str, Any] | None]]:
    if _is_parameter_dict(obj):
        yield prefix, obj
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            new_prefix = f"{prefix}.{key}" if prefix else key
            yield from _walk(value, new_prefix)
        return
    if isinstance(obj, list):
        for index, value in enumerate(obj):
            new_prefix = f"{prefix}[{index}]"
            yield from _walk(value, new_prefix)


def missing_leaves(schema_dict: dict[str, Any]) -> list[str]:
    return [
        path
        for path, leaf in iter_schema_leaves(schema_dict)
        if (leaf is None or leaf.get("value") is None) and not is_planner_skipped_path(path)
    ]


def field_source(path: str) -> FieldSource:
    if path.startswith("core.opex_") or path.startswith("core.capex_"):
        return "either"
    if path == "core.founding_capital":
        return "either"
    if any(token in path for token in _WEB_LEAF_TOKENS):
        return "web"
    return "user"


def confidence_to_float(confidence: str | float) -> float:
    if isinstance(confidence, int | float):
        return float(confidence)
    mapping = {"high": 0.9, "medium": 0.6, "low": 0.3}
    return mapping.get(confidence, 0.6)


def _status_for(confidence_label: str | float) -> ParameterStatus:
    if isinstance(confidence_label, str) and confidence_label == "low":
        return ParameterStatus.FOUND_LOW_CONFIDENCE
    if isinstance(confidence_label, int | float) and float(confidence_label) < 0.4:
        return ParameterStatus.FOUND_LOW_CONFIDENCE
    return ParameterStatus.FOUND


def navigate_schema_path(
    schema_dict: dict[str, Any],
    path: str,
    *,
    create_missing: bool = False,
) -> dict[str, Any] | None:
    current: Any = schema_dict
    segments = path.split(".")
    for raw_segment in segments[:-1]:
        match = _PATH_SEGMENT_RE.match(raw_segment)
        if match is None:
            raise ValueError(f"Unsupported schema path segment: {raw_segment!r}")
        name = match.group("name")
        index_text = match.group("index")
        if not isinstance(current, dict):
            return None
        nxt = current.get(name)
        if nxt is None and create_missing:
            nxt = {} if index_text is None else []
            current[name] = nxt
        if index_text is not None:
            if not isinstance(nxt, list):
                return None
            idx = int(index_text)
            if idx >= len(nxt):
                return None
            current = nxt[idx]
        else:
            current = nxt
        if current is None:
            return None
    last = segments[-1]
    match = _PATH_SEGMENT_RE.match(last)
    if match is None:
        raise ValueError(f"Unsupported schema path segment: {last!r}")
    name = match.group("name")
    index_text = match.group("index")
    if not isinstance(current, dict):
        return None
    leaf = current.get(name)
    if index_text is not None:
        if not isinstance(leaf, list):
            return None
        idx = int(index_text)
        if idx >= len(leaf):
            return None
        leaf = leaf[idx]
    return leaf if isinstance(leaf, dict) else None


def merge_evidence(
    schema_dict: dict[str, Any],
    dotted_path: str,
    evidence: FieldEvidence,
    *,
    expected_currency: str | None = None,
    source_urls: list[str] | None = None,
) -> dict[str, Any]:
    document = BusinessDocument.model_validate(schema_dict)
    new_schema = document.model_dump(mode="json")
    leaf = navigate_schema_path(new_schema, dotted_path)
    if leaf is None:
        raise KeyError(f"Schema path not found: {dotted_path!r}")

    # Robust against Streamlit/Jupyter hot-reload: ``isinstance(source, SourceType)``
    # can return False when the enum class identity diverges between modules after
    # a hot-reload (same name + values, different class object). Use ``.value`` if
    # the enum interface is present; otherwise treat as raw string.
    raw_source: Any = evidence.source
    source_value: str
    if hasattr(raw_source, "value") and not isinstance(raw_source, str):
        source_value = str(raw_source.value)
    elif isinstance(raw_source, str):
        # SourceType is a (str, Enum) — instances ARE strings. We still want the
        # `.value` ("WEB") rather than the str() repr ("SourceType.WEB") that
        # Python 3.12 emits by default. ``.value`` is safe because (str, Enum)
        # exposes it.
        source_value = getattr(raw_source, "value", raw_source)
    else:
        source_value = str(raw_source)
    source = SourceType(source_value)
    confidence_value = confidence_to_float(evidence.confidence)
    status = _status_for(evidence.confidence)

    # ADR-0005 §A: ``source_urls`` (when supplied) is the authoritative
    # cleaned list. The caller (``_collect_source_urls``) has already filtered
    # out the synthesis placeholder. We do NOT fall back to ``evidence.source_url``
    # when the caller supplied an explicit (possibly empty) list — the empty
    # list means "no real grounding URL available", and falling back to the
    # observer's raw value could re-introduce the synthesis URL.
    refs: list[str] = []
    caller_supplied_urls = source_urls is not None
    if source != SourceType.USER:
        for url in source_urls or ():
            if url and url not in refs:
                refs.append(url)
        # Back-compat: only fall back when caller didn't pass the list at all.
        if not refs and not caller_supplied_urls and evidence.source_url:
            refs.append(evidence.source_url)

    source_ref: str | None
    if source == SourceType.USER:
        source_ref = "planner:user_answer"
    elif refs:
        source_ref = refs[0]
    else:
        source_ref = leaf.get("source_ref")

    payload = dict(leaf)
    payload["value"] = evidence.value
    if evidence.unit is not None:
        payload["unit"] = evidence.unit
    if expected_currency is not None and is_monetary_path(dotted_path):
        payload["currency"] = expected_currency
    payload["source"] = source_value
    payload["source_ref"] = source_ref
    payload["source_refs"] = refs
    payload["confidence"] = confidence_value
    payload["status"] = status.value
    payload["notes"] = evidence.note

    patch_result = apply_schema_patch(
        document,
        BusinessSchemaPatch(
            actor=SchemaActor.ACQUISITION,
            changes=[FieldPatch(path=dotted_path, payload=payload)],
            reason="planner merged field evidence",
        ),
    )
    if not patch_result.accepted:
        raise ValueError(patch_result.rejected_reason)
    return patch_result.new_document.model_dump(mode="json")


def empty_schema_for_profile(
    profile: dict[str, Any],
    *,
    currency: str | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    schema = BusinessDocument.empty()
    changes: list[FieldPatch] = []
    if profile and isinstance(profile.get("name"), str):
        changes.append(FieldPatch(path="active_profile_name", payload=profile["name"]))
    if currency is not None:
        changes.append(FieldPatch(path="core.currency", payload=currency))
    if region is not None:
        changes.append(FieldPatch(path="core.region", payload=region))
    if changes:
        patch_result = apply_schema_patch(
            schema,
            BusinessSchemaPatch(
                actor=SchemaActor.SYSTEM,
                changes=changes,
                reason="planner empty schema profile bootstrap",
            ),
        )
        if not patch_result.accepted:
            raise ValueError(patch_result.rejected_reason)
        schema = patch_result.new_document
    return schema.model_dump(mode="json")


def is_monetary_path(path: str) -> bool:
    return any(token in path for token in _MONETARY_LEAF_TOKENS)


__all__ = [
    "confidence_to_float",
    "empty_schema_for_profile",
    "field_source",
    "is_monetary_path",
    "is_planner_skipped_path",
    "iter_schema_leaves",
    "merge_evidence",
    "missing_leaves",
    "navigate_schema_path",
]
