"""Explicit uncertainty policy for numeric business parameters."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Literal

ConfidenceInput = Literal["low", "medium", "high"] | float | None
"""Контракт хранит ``confidence`` как метку; калькулятор внутри сводит её к
числу через ``confidence_label_to_float``. Эти helpers принимают и метку, и
float (back-compat для старых снапшотов / прямых вызовов)."""


def _to_float(confidence: ConfidenceInput) -> float | None:
    """Привести метку (или float) к числу. ``None`` пробрасывается."""
    if confidence is None:
        return None
    if isinstance(confidence, str):
        from venturescope.contracts.parameters import confidence_label_to_float

        normalized = confidence.strip().lower()
        if normalized not in ("low", "medium", "high"):
            raise ValueError(f"confidence label must be one of low/medium/high, got {confidence!r}")
        return confidence_label_to_float(normalized)  # type: ignore[arg-type]
    return float(confidence)


class UncertaintyRangeSource(str, Enum):
    """Why a numeric range has this shape."""

    # The source/planner supplied an explicit valid range.
    VALID_RANGE = "VALID_RANGE"

    # The range was derived from the parameter confidence using policy bands.
    CONFIDENCE_POLICY = "CONFIDENCE_POLICY"


@dataclass(frozen=True, slots=True)
class UncertaintyRange:
    """Low/base/high range used by tornado and Monte Carlo calculations."""

    low: float
    base: float
    high: float
    source: UncertaintyRangeSource
    relative_width: float | None = None


CONFIDENCE_WIDTH_BANDS: tuple[tuple[float, float], ...] = (
    (0.8, 0.10),
    (0.6, 0.25),
    (0.4, 0.50),
    (0.0, 1.00),
)
"""Mapping from minimum confidence to relative half-width.

Examples:
- confidence 0.85 means base +/- 10%.
- confidence 0.70 means base +/- 25%.
- confidence 0.50 means base +/- 50%.
- confidence 0.30 means base +/- 100%.

An explicit valid_range on a parameter overrides this policy. Missing
confidence produces no inferred range; the calculator should block high-impact
inputs with missing confidence before reaching uncertainty analysis.
"""


def confidence_to_relative_width(confidence: ConfidenceInput) -> float | None:
    """Return relative range half-width for confidence.

    The return value is a fraction. For example, 0.25 means the inferred range is
    base * (1 - 0.25) to base * (1 + 0.25).
    """

    numeric = _to_float(confidence)
    if numeric is None:
        return None
    if not 0.0 <= numeric <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")

    for min_confidence, relative_width in CONFIDENCE_WIDTH_BANDS:
        if numeric >= min_confidence:
            return relative_width

    raise AssertionError("confidence band policy must cover confidence >= 0.0")


def build_uncertainty_range(
    *,
    base: float | None,
    confidence: ConfidenceInput = None,
    valid_range: tuple[float, float] | None = None,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> UncertaintyRange | None:
    """Build low/base/high range from an explicit range or confidence.

    valid_range wins over confidence because it is a direct statement about the
    parameter. Bounds are optional semantic constraints supplied by the caller,
    such as lower_bound=0 for non-negative costs or upper_bound=1 for rates.
    """

    if base is None:
        return None
    _validate_finite("base", base)
    _validate_optional_bound("lower_bound", lower_bound)
    _validate_optional_bound("upper_bound", upper_bound)
    if lower_bound is not None and upper_bound is not None and lower_bound > upper_bound:
        raise ValueError("lower_bound must be less than or equal to upper_bound")

    if valid_range is not None:
        low, high = _normalize_valid_range(valid_range)
        low = _apply_lower_bound(low, lower_bound)
        high = _apply_upper_bound(high, upper_bound)
        if low > high:
            raise ValueError("bounds make valid_range empty")
        return UncertaintyRange(
            low=low,
            base=base,
            high=high,
            source=UncertaintyRangeSource.VALID_RANGE,
            relative_width=None,
        )

    relative_width = confidence_to_relative_width(confidence)
    if relative_width is None:
        return None

    low = base * (1.0 - relative_width)
    high = base * (1.0 + relative_width)
    low, high = min(low, high), max(low, high)
    low = _apply_lower_bound(low, lower_bound)
    high = _apply_upper_bound(high, upper_bound)
    if low > high:
        raise ValueError("bounds make confidence-derived range empty")

    return UncertaintyRange(
        low=low,
        base=base,
        high=high,
        source=UncertaintyRangeSource.CONFIDENCE_POLICY,
        relative_width=relative_width,
    )


def combine_confidences(
    confidences: Iterable[ConfidenceInput],
) -> Literal["low", "medium", "high"] | None:
    """Return output confidence as the weakest input — метка ``low/medium/high``.

    Принимает либо метки, либо числа (back-compat). Внутри сводит к числу,
    берёт ``min``, конвертирует обратно в метку через те же пороги, что и
    Pydantic-валидатор в ``contracts.parameters``: high ≥ 0.75, medium ≥ 0.45,
    иначе low.
    """

    floats = [_to_float(c) for c in confidences]
    values = [v for v in floats if v is not None]
    if not values:
        return None
    for value in values:
        if not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
    weakest = min(values)
    if weakest >= 0.75:
        return "high"
    if weakest >= 0.45:
        return "medium"
    return "low"


def _normalize_valid_range(valid_range: tuple[float, float]) -> tuple[float, float]:
    low, high = valid_range
    _validate_finite("valid_range low", low)
    _validate_finite("valid_range high", high)
    if low > high:
        raise ValueError("valid_range low must be less than or equal to high")
    return low, high


def _validate_optional_bound(name: str, value: float | None) -> None:
    if value is not None:
        _validate_finite(name, value)


def _validate_finite(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _apply_lower_bound(value: float, lower_bound: float | None) -> float:
    if lower_bound is None:
        return value
    return max(value, lower_bound)


def _apply_upper_bound(value: float, upper_bound: float | None) -> float:
    if upper_bound is None:
        return value
    return min(value, upper_bound)
