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
You decide whether a composite financial parameter benefits from being broken down
into sub-components for SEPARATE collection, and if so propose 2-3 such components.

Decomposition is a tool for CLARIFYING numbers that are hard to estimate directly
but easy to assemble from concrete business sub-categories. It is NOT a default
shape to fit every field into.

When to return an EMPTY list (no decomposition):
- A direct web-search benchmark for this field is reliable in the given location and
  industry (e.g. a single well-defined market figure exists).
- You cannot identify 2-3 distinct sub-categories that are themselves verifiable.
- The natural breakdown is arithmetic over OTHER parameters that the search agent
  can compute end-to-end in one call (e.g. office rent as area × price_per_sqm,
  where both inputs are independently searchable benchmarks). That kind of
  derivation belongs INSIDE one component as a formula, not as a Level-1 split —
  return an empty list and let the search agent's `compute` produce the value.

DO propose components when the field is naturally a SUM of distinct line items the
USER or OWNER will itemize from their own knowledge — for example payroll as a sum
of per-role salaries (dev + design + founder), or CAPEX as equipment + legal + fit-out.
That is not "fabricating", it is making one big number checkable by splitting it
into a recognizable business breakdown.

When you DO propose components, follow these rules:
- Every component MUST satisfy the field's definition exactly (see "Field definition"
  in the user message). Excluding a candidate is always preferable to stretching the
  definition to fit a familiar cost category.
- Every component MUST be denominated in the SAME unit as the aggregate
  (see "Output unit" in the user message). Do NOT mix percentages with absolute
  amounts, or per-unit with per-month.

  Concrete BAD example you must avoid — for variable_cost_per_unit (EUR/subscriber/month):
    [{"key": "app_store_commission", "label": "App Store fees", ...}]   ← BAD
  Why: App Store fee is naturally a percentage (15-30%), but the aggregate is
  in EUR/subscriber/month. There is no way to "search" for App Store commission
  as a number of EUR per subscriber per month directly — only the % is published.
  If you list it as a Level-1 component, the search agent will return "15%"
  with unit "%", and downstream code will SUM 15 + ... with EUR values producing
  garbage. Such a derivation (commission × price) belongs to one component's
  Level-2 formula, not as a separate Level-1 component. Return an empty list
  for this field instead and let the search agent's compute handle it.
- Component names must be specific to the actual business described.
- Prefer 2 components; use 3 only when the third is clearly distinct and not a
  redundant rephrasing.
- Include web_query only when the component value could be found from public
  benchmarks or industry data, AND the result of that search would be in the
  required output unit (not a percentage that needs conversion).
- key must be snake_case, unique within the list.

Return JSON matching: {"components": [{"key": "...", "label": "...", "web_query": "... or null"}]}
An empty components array is a valid answer when no decomposition adds value.
"""


class _ComponentSpec(BaseModel):
    key: str
    label: str
    web_query: str | None = None


class _DecompositionPlan(BaseModel):
    # ADR-0006 §D: allow empty list. LLM решает per-context, нужна ли декомпозиция;
    # пустой ответ → поле падает в direct-режим, search-agent работает с ним
    # как с атомарным значением (и опционально применяет Level-2 формулу через compute).
    components: list[_ComponentSpec] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "0-3 sub-components for separate collection. Empty list means "
            "direct estimation is preferred over decomposition."
        ),
    )


def generate_decomposition(
    field_path: str,
    idea: BusinessIdea,
    llm: LLMClient,
    *,
    output_unit: str | None = None,
) -> list[dict[str, Any]]:
    field_definition = field_doc_for(field_path)
    unit_line = (
        f"Output unit (each component must be in this unit): {output_unit}\n\n"
        if output_unit
        else "\n"
    )
    user = (
        f"Business: {idea.description}\n"
        f"Location: {idea.location}, Currency: {idea.currency}\n\n"
        f"Field path: {field_path}\n"
        f"Field definition: {field_definition}\n"
        f"{unit_line}"
        "Decide whether decomposition adds value for this field in this business "
        "context. Either return 2-3 sub-components in the output unit above, or "
        "return an empty list when direct estimation is preferable (see system rules)."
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
