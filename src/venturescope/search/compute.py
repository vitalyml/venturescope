"""Safe arithmetic evaluator for the search agent's ``compute`` tool.

The agent emits a formula like ``adspend_monthly / conversion_rate / 12``
along with a ``variables`` dict. We evaluate it under tight constraints:

- Only numeric variables and the operators ``+ - * / ( )`` are allowed.
- No function calls (``abs(x)``, ``sum(...)``).
- No multiple expressions (``;``).
- All names referenced in the formula must be supplied in ``variables``.

The agent is expected to put numeric values in ``variables`` rather than
embed magic numbers in the formula string — this keeps the audit trail
readable and prevents subtle unit errors.
"""

from __future__ import annotations

import re

from simpleeval import EvalWithCompoundTypes, FeatureNotAvailable

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def evaluate_formula(formula: str, variables: dict[str, float]) -> float:
    """Evaluate ``formula`` against ``variables``; return a float.

    Raises ``ValueError`` (never ``Exception``) on any rejection so the
    agent loop can surface the message back to the model as a tool
    error and let it retry on the next turn.
    """
    if ";" in formula:
        raise ValueError("Multiple expressions are not allowed (no ';' in formulas).")

    used_names = set(_NAME_RE.findall(formula))
    missing = used_names - set(variables.keys())
    if missing:
        example = sorted(missing)[0]
        raise ValueError(
            f"Formula references variables not in `variables` dict: "
            f"{sorted(missing)}. Pass values for all of them, e.g. "
            f'variables={{"{example}": <number>, ...}}. '
            "Retry compute on your next turn with the correct variables."
        )

    # Cast to float so the agent can pass ints without surprises.
    numeric_vars: dict[str, float] = {k: float(v) for k, v in variables.items()}

    evaluator = EvalWithCompoundTypes(names=numeric_vars)
    # Drop all built-in function bindings — no abs/min/max/etc.
    evaluator.functions = {}

    try:
        result = evaluator.eval(formula)
    except FeatureNotAvailable as exc:
        raise ValueError(f"Unsafe formula construct rejected: {exc}") from exc
    except ZeroDivisionError as exc:
        raise ValueError(f"Division by zero in formula: {exc}") from exc

    return float(result)


__all__ = ["evaluate_formula"]
