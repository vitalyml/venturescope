"""Dynamic field decomposition: LLM generates sub-components for composite parameters."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from venturescope.contracts import SourceType
from venturescope.contracts.profiles import AcquisitionComponent, FieldAcquisition
from venturescope.llm.client import LLMClient
from venturescope.llm.errors import LLMError, LLMInvalidOutputError, LLMTimeoutError
from venturescope.observability.logging import get_logger

from .schema import BusinessIdea

log = get_logger(__name__)

_SYSTEM = """\
You break down a composite financial parameter into exactly 2 meaningful sub-components.

Rules:
- Generate exactly 2 components whose values sum to the total.
- Make component names specific to the actual business described.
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
    components: list[_ComponentSpec] = Field(min_length=1, max_length=2)


def generate_decomposition(
    field_path: str,
    idea: BusinessIdea,
    llm: LLMClient,
) -> list[dict[str, Any]]:
    user = (
        f"Business: {idea.description}\n"
        f"Location: {idea.location}, Currency: {idea.currency}\n\n"
        f"Decompose this monthly cost parameter into sub-components: {field_path}\n"
        "Each component value will be asked separately (user can answer 0 if not applicable)."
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
    output_unit: str = "money/month",
) -> FieldAcquisition | None:
    components: list[AcquisitionComponent] = []
    for raw in specs:
        key = str(raw.get("key", "")).strip()
        label = str(raw.get("label", "")).strip()
        if not key or not label:
            continue
        web_query: str | None = raw.get("web_query") or None
        source_pref = [SourceType.WEB, SourceType.USER] if web_query else [SourceType.USER]
        components.append(
            AcquisitionComponent(
                key=key,
                label=label,
                source_preference=source_pref,
                unit=output_unit,
                query_template=web_query,
                question_template=(f"How much per month for {label}? Enter 0 if not applicable."),
                value_kind="money",
                optional=False,
            )
        )
    if not components:
        return None
    return FieldAcquisition(mode="component_sum", components=components, output_unit=output_unit)


def build_dynamic_recipes(
    dynamic_decompositions: dict[str, list[dict[str, Any]]],
) -> dict[str, FieldAcquisition]:
    result: dict[str, FieldAcquisition] = {}
    for field_path, specs in dynamic_decompositions.items():
        recipe = recipe_from_decomposition(specs)
        if recipe is not None:
            result[field_path] = recipe
    return result


__all__ = [
    "build_dynamic_recipes",
    "generate_decomposition",
    "recipe_from_decomposition",
]
