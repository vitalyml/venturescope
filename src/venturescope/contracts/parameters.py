"""Parameter primitives for the shared business document contract."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Generic, TypeVar

from pydantic import BaseModel, field_validator


class SourceType(str, Enum):
    USER = "USER"
    DOCUMENT = "DOCUMENT"
    WEB = "WEB"
    DEFAULT = "DEFAULT"
    CALCULATED = "CALCULATED"


class ParameterStatus(str, Enum):
    MISSING = "MISSING"
    FOUND = "FOUND"
    FOUND_LOW_CONFIDENCE = "FOUND_LOW_CONFIDENCE"
    FALLBACK_DEFAULT = "FALLBACK_DEFAULT"
    USER_ASKED = "USER_ASKED"
    CALCULATED = "CALCULATED"


class GrowthPattern(str, Enum):
    LINEAR = "LINEAR"
    EXPONENTIAL = "EXPONENTIAL"
    S_CURVE = "S_CURVE"
    FLAT = "FLAT"


T = TypeVar("T")


class Parameter(BaseModel, Generic[T]):
    value: T | None = None
    unit: str | None = None
    currency: str | None = None
    valid_range: tuple[float, float] | None = None
    source: SourceType | None = None
    source_ref: str | None = None
    confidence: float | None = None
    status: ParameterStatus = ParameterStatus.MISSING
    collected_at_iteration: int | None = None
    is_high_impact: bool = False
    updated_at: datetime | None = None
    effective_period_start: date | None = None
    effective_period_end: date | None = None
    period_label: str | None = None
    notes: str | None = None

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        return value

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if len(value) != 3 or not value.isascii() or not value.isalpha() or value.upper() != value:
            raise ValueError("currency must be an ISO 4217 uppercase 3-letter code")
        return value


__all__ = [
    "GrowthPattern",
    "Parameter",
    "ParameterStatus",
    "SourceType",
]
