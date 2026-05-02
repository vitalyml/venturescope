"""Deterministic deep merge for :class:`BusinessSchema`-shaped dictionaries.

The merge rules are plan-exact:

* Dictionaries merge recursively, field by field.
* Lists of dicts merge index-wise up to ``max(len(prior), len(partial))``;
  missing slots are treated as ``{}``. List elements are never appended or
  concatenated.
* Scalar-only lists are replaced wholesale only when ``partial`` provides a
  non-null list.
* Parameter-shaped dicts (those exposing a ``value`` key) are merged with
  non-null partial fields winning; ``None``/missing values never erase a
  prior non-null value.
* Unknown keys (not present in the prior/allowed schema shape) raise
  :class:`ValueError`.
* ``ComputedMetrics`` is never touched.
"""

from __future__ import annotations

from typing import Any

from venturescope.schema.business import BusinessSchema

_COMPUTED_KEY = "computed"


def _allowed_top_level_keys() -> set[str]:
    return set(BusinessSchema.model_fields.keys())


def _allowed_nested_keys(prior: dict[str, Any], partial: dict[str, Any]) -> set[str]:
    return set(prior.keys()) | set(partial.keys())


def deep_merge(prior: dict[str, Any], partial: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(prior, dict) or not isinstance(partial, dict):
        raise TypeError("deep_merge expects two dicts at the top level")

    allowed = _allowed_top_level_keys()
    for key in partial:
        if key not in allowed:
            raise ValueError(f"Unknown top-level key in partial: {key!r}")

    result: dict[str, Any] = {}
    for key in allowed:
        if key == _COMPUTED_KEY:
            if key in prior:
                result[key] = prior[key]
            continue

        has_prior = key in prior
        has_partial = key in partial
        if not has_prior and not has_partial:
            continue

        prior_val = prior.get(key)
        partial_val = partial.get(key) if has_partial else None

        result[key] = _merge_value(prior_val, partial_val, has_partial=has_partial)

    return result


def _merge_value(prior_val: Any, partial_val: Any, *, has_partial: bool) -> Any:
    if not has_partial or partial_val is None:
        return prior_val

    if isinstance(prior_val, dict) or isinstance(partial_val, dict):
        prior_dict: dict[str, Any] = prior_val if isinstance(prior_val, dict) else {}
        partial_dict: dict[str, Any] = partial_val if isinstance(partial_val, dict) else {}
        if _is_parameter_dict(prior_dict) or _is_parameter_dict(partial_dict):
            return _merge_parameter_dict(prior_dict, partial_dict)
        return _merge_generic_dict(prior_dict, partial_dict)

    if isinstance(prior_val, list) or isinstance(partial_val, list):
        prior_list: list[Any] = prior_val if isinstance(prior_val, list) else []
        partial_list: list[Any] = partial_val if isinstance(partial_val, list) else []
        partial_provided = isinstance(partial_val, list)
        return _merge_list(prior_list, partial_list, partial_provided=partial_provided)

    return partial_val


def _merge_generic_dict(prior: dict[str, Any], partial: dict[str, Any]) -> dict[str, Any]:
    keys = _allowed_nested_keys(prior, partial)
    result: dict[str, Any] = {}
    for key in keys:
        has_prior = key in prior
        has_partial = key in partial
        prior_val = prior.get(key)
        partial_val = partial.get(key) if has_partial else None

        if has_partial and partial_val is None and has_prior:
            result[key] = prior_val
            continue

        if not has_partial:
            result[key] = prior_val
            continue

        if isinstance(prior_val, dict) or isinstance(partial_val, dict):
            pd: dict[str, Any] = prior_val if isinstance(prior_val, dict) else {}
            qd: dict[str, Any] = partial_val if isinstance(partial_val, dict) else {}
            if _is_parameter_dict(pd) or _is_parameter_dict(qd):
                result[key] = _merge_parameter_dict(pd, qd)
            else:
                result[key] = _merge_generic_dict(pd, qd)
            continue

        if isinstance(prior_val, list) or isinstance(partial_val, list):
            pl: list[Any] = prior_val if isinstance(prior_val, list) else []
            ql: list[Any] = partial_val if isinstance(partial_val, list) else []
            partial_provided = isinstance(partial_val, list)
            result[key] = _merge_list(pl, ql, partial_provided=partial_provided)
            continue

        result[key] = partial_val
    return result


def _merge_parameter_dict(prior: dict[str, Any], partial: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = dict(prior)
    for field_name, field_value in partial.items():
        if field_value is None:
            continue
        result[field_name] = field_value
    return result


def _merge_list(prior: list[Any], partial: list[Any], *, partial_provided: bool) -> list[Any]:
    if _is_scalar_list(prior) and _is_scalar_list(partial):
        if partial_provided:
            return list(partial)
        return list(prior)

    length = max(len(prior), len(partial))
    result: list[Any] = []
    for i in range(length):
        prior_item = prior[i] if i < len(prior) else {}
        partial_item = partial[i] if i < len(partial) else {}
        if not isinstance(prior_item, dict):
            prior_item = {}
        if not isinstance(partial_item, dict):
            partial_item = {}
        result.append(_merge_generic_dict(prior_item, partial_item))
    return result


def _is_parameter_dict(value: dict[str, Any]) -> bool:
    return "value" in value


def _is_scalar_list(value: list[Any]) -> bool:
    return all(not isinstance(item, dict) for item in value)
