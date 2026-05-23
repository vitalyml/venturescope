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
    ConfidenceLabel,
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


def _status_for(confidence_label: ConfidenceLabel | None) -> ParameterStatus:
    """Метка → статус. Перевода в число нет — числа живут только в калькуляторе."""
    if confidence_label == "low":
        return ParameterStatus.FOUND_LOW_CONFIDENCE
    return ParameterStatus.FOUND


def _values_match(prior: Any, current: Any) -> bool:
    """True, если значение, которое пользователь подтверждает, совпадает с тем,
    что уже лежит в leaf. Для float — допуск 1e-6 в относительной величине,
    чтобы 3.99 vs 3.990000001 не считались разными.
    """
    if prior is None or current is None:
        return False
    if isinstance(prior, int | float) and isinstance(current, int | float):
        a, b = float(prior), float(current)
        if a == b:
            return True
        scale = max(abs(a), abs(b), 1.0)
        return abs(a - b) / scale < 1e-6
    return prior == current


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


def _build_average_components(
    evidence: FieldEvidence,
    *,
    confidence_label: str,
    unit: str | None,
    currency: str | None,
    status_value: str,
    source_value: str,
) -> list[dict[str, Any]]:
    """Сделать ``Parameter.components`` из ``FieldEvidence.contributing_sources``.

    Каждый источник со значением становится отдельным компонентом: ключ —
    уникализированный domain, label.value — domain, value.value — число,
    которое поисковый агент извлёк из этого источника. Источники без
    значения пропускаются — раскладка показывает только то, что реально
    участвовало в среднем.
    """
    components: list[dict[str, Any]] = []
    seen_keys: dict[str, int] = {}
    for cs in evidence.contributing_sources:
        if cs.value is None:
            continue
        base_key = (cs.domain or "source").strip() or "source"
        seen_count = seen_keys.get(base_key, 0)
        component_key = base_key if seen_count == 0 else f"{base_key}-{seen_count + 1}"
        seen_keys[base_key] = seen_count + 1
        source_refs = [cs.url] if cs.url else []
        components.append(
            {
                "key": component_key,
                "label": {
                    "value": base_key,
                    "status": ParameterStatus.FOUND.value,
                    "source": source_value,
                    "confidence": confidence_label,
                },
                "category": {
                    "value": "search_average",
                    "status": ParameterStatus.FOUND.value,
                    "source": source_value,
                    "confidence": confidence_label,
                },
                "value": {
                    "value": float(cs.value),
                    "unit": cs.unit or unit,
                    "currency": currency,
                    "status": status_value,
                    "source": source_value,
                    "source_ref": cs.url or None,
                    "source_refs": source_refs,
                    "confidence": confidence_label,
                },
                "notes": cs.excerpt,
            }
        )
    return components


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

    # «USER подтверждает то, что мы уже нашли»: source становится USER, но число
    # не меняется. В этом случае метаданные исходного источника (web-ссылки и
    # исходную ``confidence``) сохраняем — USER-подтверждение не делает значение
    # достовернее, чем то, что подсунул web-поиск, и не должно стирать grounding.
    user_confirmed = source == SourceType.USER and _values_match(leaf.get("value"), evidence.value)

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
    elif user_confirmed:
        # Сохраняем web-ссылки из старого leaf — чтобы UI показал
        # «user · 🔗 link» и пользователь видел оригинальный источник.
        prior_refs = leaf.get("source_refs") or []
        if isinstance(prior_refs, list):
            for url in prior_refs:
                if isinstance(url, str) and url and url not in refs:
                    refs.append(url)

    # Confidence для USER-confirm берём из исходного leaf'а: уверенность web-поиска
    # к моменту подтверждения уже была вычислена и зафиксирована — пользовательское
    # «да» её не повышает.
    effective_confidence = evidence.confidence
    if user_confirmed:
        prior_confidence = leaf.get("confidence")
        if prior_confidence is not None:
            effective_confidence = prior_confidence  # type: ignore[assignment]
    status = _status_for(effective_confidence)

    source_ref: str | None
    if source == SourceType.USER:
        # Для USER-подтверждённых значений в primary ref кладём первую сохранённую
        # web-ссылку, если она есть — UI берёт её для рендера кликабельной ссылки.
        # Иначе — sentinel "planner:user_answer".
        source_ref = refs[0] if refs else "planner:user_answer"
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
    # Контракт хранит метку «low/medium/high». Для USER-подтверждения берём
    # исходную confidence из leaf (через ``effective_confidence``), чтобы
    # подтверждение не подменяло уверенность поиска.
    payload["confidence"] = effective_confidence
    payload["status"] = status.value
    payload["notes"] = evidence.note

    # ADR-0006 §E: Level-2 formula for direct-fields (rent case). Кладём только
    # когда не пишем components+aggregation ниже — Parameter validator запрещает
    # одновременное наличие формулы и SUM-разбивки. В average-кейсе компоненты
    # обязательны → формулу не сохраняем (там её и нет — это среднее, не формула).
    if evidence.formula is not None and evidence.aggregation != "average":
        payload["formula"] = evidence.formula.model_dump(mode="json")
    elif "formula" in payload:
        # USER-confirm не должен оставлять stale formula из предыдущего web-поиска
        # на leaf (мы не пересчитываем формулу при user-edit).
        payload["formula"] = None

    # Раскладка усреднённого значения: если значение получено как среднее по
    # нескольким источникам — пишем компоненты, чтобы UI калькулятора показывал
    # «как получено: cac = avg(stripe, baremetrics, profitwell)» с источниками.
    # Однокомпонентные/одно-исходниковые значения не трогают `components` —
    # это поле может быть наполнено отдельным путём (composer для агрегатов
    # типа opex_marketing_monthly через merge_component_evidence).
    if (
        evidence.aggregation == "average"
        and len(evidence.contributing_sources) >= 2
        and source != SourceType.USER
    ):
        components = _build_average_components(
            evidence,
            confidence_label=evidence.confidence,
            unit=payload.get("unit"),
            currency=payload.get("currency"),
            status_value=status.value,
            source_value=source_value,
        )
        if components:
            payload["components"] = components
            payload["aggregation"] = "AVERAGE"
            # ``components_aggregation_valid`` намеренно не выставляется: контрактный
            # патч-нормализатор всё равно сбросит его в ``None`` при смене компонентов.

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
    "empty_schema_for_profile",
    "field_source",
    "is_monetary_path",
    "is_planner_skipped_path",
    "iter_schema_leaves",
    "merge_evidence",
    "missing_leaves",
    "navigate_schema_path",
]
