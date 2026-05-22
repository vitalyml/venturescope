from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from venturescope.contracts import (
    BusinessDocument,
    BusinessSchemaPatch,
    ConfidenceLabel,
    FieldPatch,
    ParameterAggregation,
    ParameterStatus,
    SchemaActor,
    SourceType,
    apply_schema_patch,
)
from venturescope.contracts.profiles import AcquisitionComponent, FieldAcquisition
from venturescope.contracts.uncertainty import combine_confidences

from .schema import Attempt, BusinessIdea, FieldEvidence
from .schema_adapter import is_monetary_path, navigate_schema_path

ActionableAcquisitionAction = Literal["search", "ask_user"]

_ERROR_PATH_RE = re.compile(r"(?P<path>[a-zA-Z_]\w*(?:\[\d+\])?(?:\.[a-zA-Z_]\w*(?:\[\d+\])?)+)")


@dataclass(frozen=True, slots=True)
class AcquisitionTask:
    action: ActionableAcquisitionAction
    target_field: str
    target_component: str
    query_or_question: str
    reasoning: str


def parse_field_acquisition(raw: Mapping[str, Any] | None) -> dict[str, FieldAcquisition]:
    if not raw:
        return {}
    recipes: dict[str, FieldAcquisition] = {}
    for path, recipe in raw.items():
        if isinstance(recipe, FieldAcquisition):
            recipes[str(path)] = recipe
        else:
            recipes[str(path)] = FieldAcquisition.model_validate(recipe)
    return recipes


def is_derived_field(path: str, recipes: Mapping[str, FieldAcquisition]) -> bool:
    recipe = recipes.get(path)
    return recipe is not None and recipe.mode != "direct" and not recipe.allow_direct


def attempt_key(target_field: str, target_component: str | None = None) -> str:
    if target_component is None:
        return target_field
    return f"{target_field}#{target_component}"


def actionable_missing_fields(
    missing: list[str],
    recipes: Mapping[str, FieldAcquisition],
) -> list[str]:
    return [path for path in missing if not is_derived_field(path, recipes)]


def acquisition_task_summary(
    recipes: Mapping[str, FieldAcquisition],
    schema_dict: dict[str, Any],
) -> list[str]:
    tasks: list[str] = []
    for path, recipe in recipes.items():
        if recipe.mode == "direct" or _leaf_value(schema_dict, path) is not None:
            continue
        component = _first_missing_component(schema_dict, path, recipe)
        if component is not None:
            tasks.append(f"{path}#{component.key}: {component.label}")
    return tasks


def next_acquisition_task(
    *,
    recipes: Mapping[str, FieldAcquisition],
    schema_dict: dict[str, Any],
    attempts: Mapping[str, Sequence[Attempt | Mapping[str, Any]]],
    idea: BusinessIdea,
    last_calculation_errors: list[str],
    max_attempts_per_field: int,
    only_field: str | None = None,
) -> AcquisitionTask | None:
    for path in _prioritized_paths(recipes, last_calculation_errors, only_field=only_field):
        recipe = recipes[path]
        if recipe.mode == "direct" or _leaf_value(schema_dict, path) is not None:
            continue
        component = _first_missing_component(schema_dict, path, recipe)
        if component is None:
            continue

        key = attempt_key(path, component.key)
        history = attempts.get(key, [])
        search_count = sum(1 for attempt in history if _attempt_action(attempt) == "search")
        ask_count = sum(1 for attempt in history if _attempt_action(attempt) == "ask_user")

        source_preference = recipe.effective_source_preference(component)
        if SourceType.WEB in source_preference and component.query_template and search_count == 0:
            return AcquisitionTask(
                action="search",
                target_field=path,
                target_component=component.key,
                query_or_question=_render_template(component.query_template, idea, component),
                reasoning=f"Research component '{component.label}' for derived field {path}.",
            )

        if ask_count < max_attempts_per_field:
            return AcquisitionTask(
                action="ask_user",
                target_field=path,
                target_component=component.key,
                query_or_question=_render_template(
                    component.question_template or f"What should we assume for {component.label}?",
                    idea,
                    component,
                ),
                reasoning=f"Ask for component '{component.label}' instead of aggregate {path}.",
            )
    return None


def compose_ready_fields(
    schema_dict: dict[str, Any],
    recipes: Mapping[str, FieldAcquisition],
    *,
    expected_currency: str | None,
) -> dict[str, Any]:
    current = schema_dict
    for path, recipe in recipes.items():
        if recipe.mode == "direct":
            continue
        leaf = navigate_schema_path(current, path)
        if leaf is None:
            continue
        payload = _compose_payload_if_ready(
            current,
            path,
            recipe,
            dict(leaf),
            expected_currency=expected_currency,
            force=False,
        )
        if payload is None:
            continue
        current = _apply_parameter_payload(current, path, payload, "planner composed ready field")
    return current


def merge_component_evidence(
    schema_dict: dict[str, Any],
    target_field: str,
    target_component: str,
    recipe: FieldAcquisition,
    evidence: FieldEvidence,
    *,
    expected_currency: str | None,
    source_urls: list[str] | None = None,
) -> dict[str, Any]:
    component = _component_by_key(recipe, target_component)
    if component is None:
        raise KeyError(f"Acquisition component not found: {target_field}#{target_component}")

    document = BusinessDocument.model_validate(schema_dict)
    new_schema = document.model_dump(mode="json")
    leaf = navigate_schema_path(new_schema, target_field)
    if leaf is None:
        raise KeyError(f"Schema path not found: {target_field!r}")

    payload = dict(leaf)
    existing_components = [
        dict(item) for item in payload.get("components", []) if isinstance(item, Mapping)
    ]
    next_component = _component_payload(
        component,
        evidence,
        expected_currency=expected_currency,
        monetary_target=_is_monetary_target(target_field, recipe),
        source_urls=source_urls,
    )
    components = [
        existing for existing in existing_components if existing.get("key") != target_component
    ]
    components.append(next_component)
    payload["components"] = _sort_components(components, recipe)
    payload["components_aggregation_valid"] = None

    composed = _compose_payload_if_ready(
        new_schema,
        target_field,
        recipe,
        payload,
        expected_currency=expected_currency,
        force=True,
    )
    if composed is not None:
        payload = composed

    return _apply_parameter_payload(
        document.model_dump(mode="json"),
        target_field,
        payload,
        f"planner merged component evidence for {target_component}",
    )


def component_label(
    recipes: Mapping[str, FieldAcquisition],
    target_field: str,
    target_component: str | None,
) -> str | None:
    if target_component is None:
        return None
    recipe = recipes.get(target_field)
    if recipe is None:
        return None
    component = _component_by_key(recipe, target_component)
    return component.label if component else None


def component_prompt_context(
    recipes: Mapping[str, FieldAcquisition],
    target_field: str,
    target_component: str | None,
) -> str | None:
    if target_component is None:
        return None
    recipe = recipes.get(target_field)
    if recipe is None:
        return None
    component = _component_by_key(recipe, target_component)
    if component is None:
        return None
    unit = f", unit={component.unit}" if component.unit else ""
    return f"{component.label} component (value_kind={component.value_kind}{unit})"


def _prioritized_paths(
    recipes: Mapping[str, FieldAcquisition],
    last_calculation_errors: list[str],
    *,
    only_field: str | None,
) -> list[str]:
    if only_field is not None:
        return [only_field] if only_field in recipes else []

    paths: list[str] = []
    for error in last_calculation_errors:
        match = _ERROR_PATH_RE.search(error)
        if match is None:
            continue
        path = match.group("path")
        if path in recipes and path not in paths:
            paths.append(path)
    for path in recipes:
        if path not in paths:
            paths.append(path)
    return paths


def _first_missing_component(
    schema_dict: dict[str, Any],
    target_field: str,
    recipe: FieldAcquisition,
) -> AcquisitionComponent | None:
    component_map = _component_map(navigate_schema_path(schema_dict, target_field))
    for component in recipe.components:
        if component.optional:
            continue
        existing = component_map.get(component.key)
        if not _component_has_value(existing):
            return component
    return None


def _component_by_key(
    recipe: FieldAcquisition,
    target_component: str,
) -> AcquisitionComponent | None:
    for component in recipe.components:
        if component.key == target_component:
            return component
    return None


def _attempt_action(attempt: Attempt | Mapping[str, Any]) -> str | None:
    action = getattr(attempt, "action", None)
    if action is None and isinstance(attempt, Mapping):
        action = attempt.get("action")
    return str(action) if action is not None else None


def _component_has_value(component_payload: Mapping[str, Any] | None) -> bool:
    if component_payload is None:
        return False
    value_payload = component_payload.get("value")
    if not isinstance(value_payload, Mapping):
        return False
    return value_payload.get("value") is not None


def _component_map(leaf: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    if not isinstance(leaf, Mapping):
        return {}
    components = leaf.get("components")
    if not isinstance(components, list):
        return {}
    return {
        str(component.get("key")): component
        for component in components
        if isinstance(component, Mapping) and component.get("key")
    }


def _component_payload(
    component: AcquisitionComponent,
    evidence: FieldEvidence,
    *,
    expected_currency: str | None,
    monetary_target: bool,
    source_urls: list[str] | None = None,
) -> dict[str, Any]:
    source = evidence.source
    confidence_label = evidence.confidence
    # ADR-0005 §A: prefer caller-provided cleaned URL list over evidence.source_url
    # (which may still echo the synthesis placeholder the observer copied).
    # An explicitly-supplied empty list signals "no real grounding URL available";
    # do NOT fall back to evidence.source_url in that case.
    refs: list[str] = []
    caller_supplied_urls = source_urls is not None
    if source != SourceType.USER:
        for url in source_urls or ():
            if url and url not in refs:
                refs.append(url)
        if not refs and not caller_supplied_urls and evidence.source_url:
            refs.append(evidence.source_url)
    if source == SourceType.USER:
        primary_ref: str | None = "planner:user_answer"
    elif refs:
        primary_ref = refs[0]
    else:
        primary_ref = None
    # Robust against Streamlit/Jupyter hot-reload (see schema_adapter.merge_evidence):
    # after reload, ``isinstance(source, SourceType)`` can return False because the
    # imported ``SourceType`` is a fresh class object while the evidence still
    # carries an instance of the previous one. The naive fallback ``str(source)``
    # yields ``"SourceType.WEB"`` on Python 3.11+ (str-Enum repr), which then fails
    # Pydantic enum validation downstream.
    raw_source: Any = source
    if hasattr(raw_source, "value") and not isinstance(raw_source, str):
        source_value = str(raw_source.value)
    elif isinstance(raw_source, str):
        source_value = getattr(raw_source, "value", raw_source)
    else:
        source_value = str(raw_source)
    value_payload: dict[str, Any] = {
        "value": evidence.value,
        "unit": evidence.unit or component.unit,
        "source": source_value,
        "source_ref": primary_ref,
        "source_refs": refs,
        "confidence": confidence_label,
        "status": _status_for(confidence_label),
        "notes": evidence.note,
    }
    if monetary_target and component.value_kind != "percent" and expected_currency is not None:
        value_payload["currency"] = expected_currency

    # Метаданные компонента (value_kind, weight) — синтетика «DEFAULT»; ставим
    # ``high`` как нейтральную метку (раньше тут было 1.0).
    attributes: dict[str, Any] = {
        "value_kind": {
            "value": component.value_kind,
            "source": "DEFAULT",
            "confidence": "high",
            "status": "FOUND",
        }
    }
    if component.weight is not None:
        attributes["weight"] = {
            "value": component.weight,
            "source": "DEFAULT",
            "confidence": "high",
            "status": "FOUND",
        }

    return {
        "key": component.key,
        "label": {
            "value": component.label,
            "source": "DEFAULT",
            "confidence": "high",
            "status": "FOUND",
        },
        "value": value_payload,
        "attributes": attributes,
    }


def _compose_payload_if_ready(
    schema_dict: dict[str, Any],
    target_field: str,
    recipe: FieldAcquisition,
    payload: dict[str, Any],
    *,
    expected_currency: str | None,
    force: bool,
) -> dict[str, Any] | None:
    if payload.get("value") is not None and not force:
        return None
    component_map = _component_map(payload)
    if any(
        not component.optional and not _component_has_value(component_map.get(component.key))
        for component in recipe.components
    ):
        return None

    if recipe.mode == "component_sum":
        value = _sum_components(recipe, component_map)
        aggregation = ParameterAggregation.SUM.value
    elif recipe.mode == "percent_of_reference_plus_sum":
        reference = _leaf_value(schema_dict, recipe.reference_path or "")
        if reference is None:
            return None
        value = _sum_percent_and_money_components(recipe, component_map, reference)
        aggregation = ParameterAggregation.SUM.value
    elif recipe.mode == "weighted_average":
        value = _weighted_average(recipe, component_map)
        aggregation = ParameterAggregation.WEIGHTED_AVERAGE.value
    else:
        return None

    if value is None:
        return None

    confidence_labels: list[ConfidenceLabel] = []
    for component in recipe.components:
        if component.key not in component_map:
            continue
        component_confidence = _component_confidence(component_map[component.key])
        if component_confidence is not None:
            confidence_labels.append(component_confidence)
    # «Слабейшая из доступных» — та же политика, что у combine_confidences.
    # Если меток нет вовсе (компонент без confidence), не выдумываем число —
    # ставим medium как нейтральную метку (раньше тут было 0.6).
    confidence: ConfidenceLabel = combine_confidences(confidence_labels) or "medium"

    composed = dict(payload)
    composed.update(
        {
            "value": value,
            "unit": recipe.output_unit
            or payload.get("unit")
            or _first_component_unit(component_map),
            "source": SourceType.CALCULATED.value,
            "source_ref": "planner:component_composer",
            "confidence": confidence,
            "status": ParameterStatus.CALCULATED.value,
            "aggregation": aggregation,
            "notes": "Derived from components: "
            + ", ".join(component.label for component in recipe.components),
        }
    )
    if _is_monetary_target(target_field, recipe) and expected_currency is not None:
        composed["currency"] = expected_currency
    return composed


def _sum_components(
    recipe: FieldAcquisition,
    component_map: Mapping[str, Mapping[str, Any]],
) -> float | None:
    total = 0.0
    for component in recipe.components:
        if component.optional and component.key not in component_map:
            continue
        value = _component_float(component_map.get(component.key))
        if value is None:
            return None
        total += value
    return total


def _sum_percent_and_money_components(
    recipe: FieldAcquisition,
    component_map: Mapping[str, Mapping[str, Any]],
    reference: float,
) -> float | None:
    total = 0.0
    for component in recipe.components:
        if component.optional and component.key not in component_map:
            continue
        raw_value = _component_float(component_map.get(component.key))
        if raw_value is None:
            return None
        if component.value_kind == "percent":
            total += reference * _normalize_percent(raw_value)
        else:
            total += raw_value
    return total


def _weighted_average(
    recipe: FieldAcquisition,
    component_map: Mapping[str, Mapping[str, Any]],
) -> float | None:
    weighted_total = 0.0
    total_weight = 0.0
    equal_weight = 1.0 / max(len(recipe.components), 1)
    for component in recipe.components:
        if component.optional and component.key not in component_map:
            continue
        value = _component_float(component_map.get(component.key))
        if value is None:
            return None
        weight = component.weight if component.weight is not None else equal_weight
        weighted_total += value * weight
        total_weight += weight
    if total_weight == 0:
        return None
    return weighted_total / total_weight


def _normalize_percent(value: float) -> float:
    # Percent components are stored as 0-100 values by observer extraction rules.
    return value / 100.0


def _component_float(component_payload: Mapping[str, Any] | None) -> float | None:
    if component_payload is None:
        return None
    value_payload = component_payload.get("value")
    if not isinstance(value_payload, Mapping):
        return None
    value = value_payload.get("value")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _component_confidence(component_payload: Mapping[str, Any]) -> ConfidenceLabel | None:
    """Метка confidence компонента или None — float'ов тут больше не бывает.

    Если в сохранённой схеме лежит legacy-float — пропускаем (валидатор контракта
    уже сконвертирует его в метку при следующей загрузке документа).
    """
    value_payload = component_payload.get("value")
    if not isinstance(value_payload, Mapping):
        return None
    confidence = value_payload.get("confidence")
    if isinstance(confidence, str) and confidence in ("low", "medium", "high"):
        return confidence  # type: ignore[return-value]
    return None


def _first_component_unit(component_map: Mapping[str, Mapping[str, Any]]) -> str | None:
    for component in component_map.values():
        value_payload = component.get("value")
        if isinstance(value_payload, Mapping) and value_payload.get("unit"):
            return str(value_payload["unit"])
    return None


def _sort_components(
    components: list[dict[str, Any]],
    recipe: FieldAcquisition,
) -> list[dict[str, Any]]:
    order = {component.key: index for index, component in enumerate(recipe.components)}
    return sorted(components, key=lambda item: order.get(str(item.get("key")), len(order)))


def _apply_parameter_payload(
    schema_dict: dict[str, Any],
    target_field: str,
    payload: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    document = BusinessDocument.model_validate(schema_dict)
    patch_result = apply_schema_patch(
        document,
        BusinessSchemaPatch(
            actor=SchemaActor.ACQUISITION,
            changes=[FieldPatch(path=target_field, payload=payload)],
            reason=reason,
        ),
    )
    if not patch_result.accepted:
        raise ValueError(patch_result.rejected_reason)
    return patch_result.new_document.model_dump(mode="json")


def _leaf_value(schema_dict: dict[str, Any], path: str) -> float | None:
    leaf = navigate_schema_path(schema_dict, path)
    if leaf is None:
        return None
    value = leaf.get("value")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _render_template(
    template: str,
    idea: BusinessIdea,
    component: AcquisitionComponent,
) -> str:
    return template.format(
        component_label=component.label,
        currency=idea.currency,
        location=idea.location,
        business_description=idea.description,
        target_audience=idea.target_audience or "",
    )


def _is_monetary_target(target_field: str, recipe: FieldAcquisition) -> bool:
    if recipe.output_unit and "money" in recipe.output_unit:
        return True
    return is_monetary_path(target_field)


def _status_for(confidence: ConfidenceLabel | None) -> str:
    """Метка → статус. Числовых порогов в планнере больше нет — те же правила,
    что у ``schema_adapter._status_for``: low ⇒ FOUND_LOW_CONFIDENCE, иначе FOUND."""
    if confidence == "low":
        return ParameterStatus.FOUND_LOW_CONFIDENCE.value
    return ParameterStatus.FOUND.value


__all__ = [
    "AcquisitionTask",
    "actionable_missing_fields",
    "acquisition_task_summary",
    "attempt_key",
    "component_label",
    "component_prompt_context",
    "compose_ready_fields",
    "is_derived_field",
    "merge_component_evidence",
    "next_acquisition_task",
    "parse_field_acquisition",
]
