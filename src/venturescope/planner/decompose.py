"""Dynamic field decomposition: LLM generates sub-components for composite parameters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field

from venturescope.contracts import SourceType
from venturescope.contracts.field_docs import field_doc_for
from venturescope.contracts.profiles import AcquisitionComponent, FieldAcquisition
from venturescope.llm.client import LLMClient
from venturescope.llm.errors import LLMError, LLMInvalidOutputError, LLMTimeoutError
from venturescope.observability.logging import get_logger

from .schema import BusinessIdea

log = get_logger(__name__)

_SYSTEM = """\
You break down a composite financial parameter into 2 or 3 meaningful sub-components.

Rules:
- Every component MUST satisfy the field's definition exactly (see "Field definition"
  in the user message). If a candidate cost does not fit that definition — for example,
  if the field is per-unit and the cost is a fixed monthly overhead — exclude it. Do
  not stretch the definition to fit a familiar cost category.
- Make component names specific to the actual business described.
- Generate 2 or 3 components. Prefer 3 only when the third component is clearly distinct
  and not a redundant rephrasing. If fewer than 2 candidates truly fit the definition,
  return an empty list rather than padding with stretched ones.
- Include web_query only when the value could be found from public benchmarks or industry data. \
  Otherwise set it to null.
- key must be snake_case, unique within the list.

Return JSON matching: {"components": [{"key": "...", "label": "...", "web_query": "... or null"}]}
"""


class _ComponentSpec(BaseModel):
    key: str
    label: str
    web_query: str | None = None


class _DecompositionPlan(BaseModel):
    components: list[_ComponentSpec] = Field(min_length=2, max_length=3)


def generate_decomposition(
    field_path: str,
    idea: BusinessIdea,
    llm: LLMClient,
) -> list[dict[str, Any]]:
    field_definition = field_doc_for(field_path)
    user = (
        f"Business: {idea.description}\n"
        f"Location: {idea.location}, Currency: {idea.currency}\n\n"
        f"Field path: {field_path}\n"
        f"Field definition: {field_definition}\n\n"
        "Decompose this parameter into sub-components that strictly satisfy the "
        "field definition above. Each component value will be asked separately "
        "(user can answer 0 if not applicable)."
    )
    try:
        result = llm.structured(_SYSTEM, user, schema=_DecompositionPlan, temperature=0.0)
        return [spec.model_dump() for spec in result.components]
    except (LLMError, LLMInvalidOutputError, LLMTimeoutError, Exception) as exc:
        log.bind(**{"field_path": field_path, "error_class": type(exc).__name__}).warning(
            "decomposition generation failed for %s: %s" % (field_path, exc)  # noqa: UP031
        )
        return []


def recipe_from_decomposition(
    specs: list[dict[str, Any]],
    *,
    mode: str = "component_sum",
    output_unit: str = "money/month",
    source_preference: list[SourceType] | None = None,
) -> FieldAcquisition | None:
    components: list[AcquisitionComponent] = []
    for raw in specs:
        key = str(raw.get("key", "")).strip()
        label = str(raw.get("label", "")).strip()
        if not key or not label:
            continue
        web_query: str | None = raw.get("web_query") or None
        # Per-component source_preference is left unset so the parent recipe's
        # source_preference (from JSON profile) wins via effective_source_preference.
        # A component-level value would only override if explicitly set elsewhere.
        components.append(
            AcquisitionComponent(
                key=key,
                label=label,
                source_preference=None,
                unit=output_unit,
                query_template=web_query,
                question_template=(f"How much per month for {label}? Enter 0 if not applicable."),
                optional=False,
            )
        )
    if not components:
        return None
    return FieldAcquisition(
        mode=mode,  # type: ignore[arg-type]
        components=components,
        output_unit=output_unit,
        source_preference=source_preference,
    )


def build_dynamic_recipes(
    dynamic_decompositions: Mapping[str, list[dict[str, Any]]],
    static_field_acquisition: Mapping[str, Any] | None = None,
) -> dict[str, FieldAcquisition]:
    """Combine LLM-generated component lists with the static parent metadata
    declared in the profile JSON (mode, output_unit, source_preference). Paths
    without a static parent fall back to defaults.
    """
    result: dict[str, FieldAcquisition] = {}
    static = static_field_acquisition or {}
    for field_path, specs in dynamic_decompositions.items():
        if not specs:
            continue
        parent = static.get(field_path) or {}
        if isinstance(parent, FieldAcquisition):
            mode = parent.mode
            output_unit = parent.output_unit or "money/month"
            source_preference = parent.source_preference
        else:
            mode = parent.get("mode", "component_sum")
            output_unit = parent.get("output_unit", "money/month")
            raw_pref = parent.get("source_preference")
            source_preference = (
                [SourceType(item) for item in raw_pref] if isinstance(raw_pref, list) else None
            )
        recipe = recipe_from_decomposition(
            specs,
            mode=mode,
            output_unit=output_unit,
            source_preference=source_preference,
        )
        if recipe is not None:
            result[field_path] = recipe
    return result


__all__ = [
    "build_dynamic_recipes",
    "generate_decomposition",
    "recipe_from_decomposition",
]
