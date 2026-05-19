"""Tests for venturescope.search.compute.evaluate_formula."""

from __future__ import annotations

import pytest

from venturescope.search.compute import evaluate_formula


class TestEvaluateFormulaHappy:
    def test_simple_arithmetic(self) -> None:
        assert evaluate_formula("a + b", {"a": 2, "b": 3}) == 5.0

    def test_full_arithmetic(self) -> None:
        assert evaluate_formula("(a + b) * c / d", {"a": 1, "b": 4, "c": 6, "d": 3}) == 10.0

    def test_int_variables_coerced(self) -> None:
        # User passes ints; evaluator must accept and return float.
        result = evaluate_formula("a * b", {"a": 7, "b": 8})
        assert result == 56.0
        assert isinstance(result, float)

    def test_percentage_pattern(self) -> None:
        # The agent is expected to write `value * pct / 100` when the
        # sub-search returned a percent. Sanity check the pattern.
        assert (
            evaluate_formula(
                "revenue * marketing_pct / 100",
                {"revenue": 700_000, "marketing_pct": 8},
            )
            == 56_000.0
        )


class TestEvaluateFormulaRejections:
    def test_rejects_semicolon(self) -> None:
        with pytest.raises(ValueError, match="Multiple expressions"):
            evaluate_formula("a + b; c * d", {"a": 1, "b": 2, "c": 3, "d": 4})

    def test_rejects_missing_variable(self) -> None:
        with pytest.raises(ValueError, match="not in `variables` dict"):
            evaluate_formula("a + ghost", {"a": 1})

    def test_rejects_function_call_via_missing_variable(self) -> None:
        # `abs(a)` parses as name `abs` (treated as a variable) + `(a)`.
        # Since `abs` isn't in variables it's caught before simpleeval runs.
        with pytest.raises(ValueError, match="not in `variables` dict"):
            evaluate_formula("abs(a)", {"a": -5})

    def test_rejects_division_by_zero(self) -> None:
        with pytest.raises(ValueError, match="Division by zero"):
            evaluate_formula("a / b", {"a": 10, "b": 0})
