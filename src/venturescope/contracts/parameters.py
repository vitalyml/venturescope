"""Parameter primitives for the shared business document contract."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, Field, field_validator, model_validator

ConfidenceLabel = Literal["low", "medium", "high"]
"""Лаконичная метка уверенности.

В контракте хранится именно строковая метка — её и поставщик (LLM),
и UI понимают одинаково. Перевод в число (для policy-bands в tornado /
Monte Carlo или для ``combine_confidences``) делает только калькулятор
через ``confidence_label_to_float``.
"""

_CONFIDENCE_FLOAT_BUCKETS: tuple[tuple[float, ConfidenceLabel], ...] = (
    (0.75, "high"),
    (0.45, "medium"),
    (0.0, "low"),
)


def _coerce_confidence_label(value: object) -> ConfidenceLabel | None:
    """Принять либо строковую метку, либо float (legacy) и вернуть метку.

    Backward-compat: старые снапшоты и тесты могли писать число; приводим к
    бакету по тем же порогам, что в ``planner.schema_adapter.confidence_to_float``
    (high≈0.9, medium≈0.6, low≈0.3).
    """
    if value is None:
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("low", "medium", "high"):
            return lowered  # type: ignore[return-value]
        raise ValueError(f"confidence label must be one of low/medium/high, got {value!r}")
    if isinstance(value, bool):
        # bool is subclass of int — отсечь раньше, иначе True станет high.
        raise ValueError("confidence must be a label or number, not bool")
    if isinstance(value, int | float):
        numeric = float(value)
        if not 0.0 <= numeric <= 1.0:
            raise ValueError("confidence number must be between 0.0 and 1.0")
        for threshold, label in _CONFIDENCE_FLOAT_BUCKETS:
            if numeric >= threshold:
                return label
        return "low"
    raise ValueError(f"unsupported confidence value type: {type(value).__name__}")


def confidence_label_to_float(label: ConfidenceLabel | None) -> float | None:
    """Перевести метку в число для арифметики калькулятора.

    Зеркало старого ``planner.schema_adapter.confidence_to_float``: high=0.9,
    medium=0.6, low=0.3. ``None`` пробрасывается как ``None``.
    """
    if label is None:
        return None
    return {"high": 0.9, "medium": 0.6, "low": 0.3}[label]


class SourceType(str, Enum):
    USER = "USER"
    DOCUMENT = "DOCUMENT"
    WEB = "WEB"
    DEFAULT = "DEFAULT"
    CALCULATED = "CALCULATED"


class ParameterStatus(str, Enum):
    """Collection/calculation state of a parameter.

    These statuses are intentionally explicit because downstream agents use them
    to decide whether a value can be used, must be clarified, or should be
    hidden from numeric conclusions.
    """

    # No usable value exists yet.
    MISSING = "MISSING"

    # A usable value was found or provided with acceptable confidence.
    FOUND = "FOUND"

    # A value exists, but its confidence is low enough to require caution.
    FOUND_LOW_CONFIDENCE = "FOUND_LOW_CONFIDENCE"

    # A non-user fallback was used. V1 calculators must not use this for
    # high-impact inputs that directly affect numeric results.
    FALLBACK_DEFAULT = "FALLBACK_DEFAULT"

    # The system has already asked the user/planner for this missing value.
    USER_ASKED = "USER_ASKED"

    # The value was produced by deterministic system logic from other fields.
    CALCULATED = "CALCULATED"

    # A metric cannot be computed from the current inputs, but would be relevant
    # if the missing or invalid prerequisite became available.
    UNAVAILABLE = "UNAVAILABLE"

    # A metric is deliberately absent because it does not apply to this model or
    # scenario, for example CAC payback when there is no paid acquisition.
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ParameterAggregation(str, Enum):
    SUM = "SUM"
    AVERAGE = "AVERAGE"
    WEIGHTED_AVERAGE = "WEIGHTED_AVERAGE"
    MIN = "MIN"
    MAX = "MAX"


T = TypeVar("T")
ComponentAttributeValue = str | int | float | bool


class FormulaComponent(BaseModel):
    """Одна переменная внутри Level-2 формулы (или один слагаемый Level-1 SUM-а).

    Аналог ``ui.calculator.FormulaComponent``, но Pydantic — чтобы лежать в
    снапшотах и `Parameter.formula`. Поднят сюда из UI-слоя (ADR-0006 §B),
    расширен provenance-полями для per-variable аудита (ADR-0006 §C).

    ``sub_formula`` опционально хранит «формулу-внутри-компонента» — нужно для
    UI, чтобы breakdown Level-1 SUM показывал, что внутри одного компонента
    значение получено формулой (``equipment = price_per_laptop × team_size``).
    Не сериализуется как часть Level-2 формулы поля (там вложенности нет),
    но допустимо в проекциях ``_formula_from_parameter`` для UI.
    """

    label: str
    value: float | None = None
    unit: str | None = None
    source_url: str | None = None
    source_refs: list[str] = Field(default_factory=list)
    confidence: ConfidenceLabel | None = None
    note: str | None = None
    sub_formula: Formula | None = None

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, value: object) -> ConfidenceLabel | None:
        return _coerce_confidence_label(value)


class Formula(BaseModel):
    """Plain-text формула + значения её переменных с источниками.

    ``expression`` — самодостаточная строка вида ``area * price_per_sqm``
    (только ``+ - * / ()`` и имена переменных, см. ``search/compute.py``).
    ``components`` — переменные формулы со значениями и источниками,
    те самые, что прошли grounding-проверку в search-агенте.
    """

    expression: str
    components: list[FormulaComponent] = Field(default_factory=list)


class AtomicParameter(BaseModel, Generic[T]):
    """Parameter metadata without nested components.

    Used inside one-level component breakdowns so components can carry
    provenance without making Parameter recursively composite.
    """

    value: T | None = None
    unit: str | None = None
    currency: str | None = None
    valid_range: tuple[float, float] | None = None
    source: SourceType | None = None
    source_ref: str | None = None
    # ADR-0005 §A: full list of supporting URLs for this value (e.g. all
    # grounding URLs from a web search). ``source_ref`` (singular) is kept
    # as the primary/canonical URL — typically ``source_refs[0]`` — for
    # back-compat with existing snapshots and UI.
    source_refs: list[str] = Field(default_factory=list)
    confidence: ConfidenceLabel | None = None
    status: ParameterStatus = ParameterStatus.MISSING
    collected_at_iteration: int | None = None
    is_high_impact: bool = False
    updated_at: datetime | None = None
    effective_period_start: date | None = None
    effective_period_end: date | None = None
    period_label: str | None = None
    notes: str | None = None
    # ADR-0006: Level-2 derivation. Когда значение получено арифметической
    # формулой (search-agent ``compute``), здесь лежит формула + её переменные
    # с источниками. ``None`` — значение атомарное, без формулы.
    formula: Formula | None = None

    @field_validator("confidence", mode="before")
    @classmethod
    def validate_confidence(cls, value: object) -> ConfidenceLabel | None:
        return _coerce_confidence_label(value)

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if len(value) != 3 or not value.isascii() or not value.isalpha() or value.upper() != value:
            raise ValueError("currency must be an ISO 4217 uppercase 3-letter code")
        return value


class ParameterComponent(BaseModel):
    key: str
    label: AtomicParameter[str] = Field(default_factory=lambda: AtomicParameter[str]())
    category: AtomicParameter[str] = Field(default_factory=lambda: AtomicParameter[str]())
    value: AtomicParameter[float] = Field(default_factory=lambda: AtomicParameter[float]())
    attributes: dict[str, AtomicParameter[ComponentAttributeValue]] = Field(default_factory=dict)
    notes: str | None = None

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("component key must not be empty")
        return normalized


class Parameter(AtomicParameter[T], Generic[T]):
    aggregation: ParameterAggregation | None = None
    components_aggregation_valid: bool | None = None
    components: list[ParameterComponent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _formula_xor_components(self) -> Parameter[T]:
        """ADR-0006 §C: `formula` (Level 2) и `components+aggregation` (Level 1)
        — это разные способы сборки одного числа. Одновременно — противоречие.
        """
        if self.formula is not None and (self.components or self.aggregation is not None):
            raise ValueError(
                "Parameter cannot carry both `formula` (Level-2 derivation) and "
                "`components`/`aggregation` (Level-1 SUM); pick one path"
            )
        return self


__all__ = [
    "AtomicParameter",
    "ComponentAttributeValue",
    "ConfidenceLabel",
    "Formula",
    "FormulaComponent",
    "Parameter",
    "ParameterAggregation",
    "ParameterComponent",
    "ParameterStatus",
    "SourceType",
    "confidence_label_to_float",
]
