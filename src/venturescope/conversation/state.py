"""Conversation graph state and schema path helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, ClassVar, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from venturescope.conversation.router_adapter import RouterAdapterSession

FIELD_TO_PATH: dict[str, str | None] = {
    "price_per_unit": "revenue_streams[0].price_per_unit",
    "units_per_month_initial": "revenue_streams[0].units_per_month_initial",
    "variable_cost_per_unit": "revenue_streams[0].variable_cost_per_unit",
    "founding_capital": "core.founding_capital",
    "team_size": "core.team_size",
    "opex_salaries_monthly": "core.opex_salaries_monthly",
    "opex_rent_utilities_monthly": "core.opex_rent_utilities_monthly",
    "capex_initial": "core.capex_initial",
    "monthly_churn_rate": "customer_dynamics.monthly_churn_rate",
    "acquisition_cost_per_customer": "customer_dynamics.acquisition_cost_per_customer",
    "gross_margin_target": "revenue_streams[0].gross_margin_target",
    "cash_gap_days": "core.cash_gap_days",
    "inventory_turnover_ratio": "core.inventory_turnover_ratio",
    "customer_segment": None,
}

PATH_TO_FIELD: dict[str, str] = {
    path: field_name for field_name, path in FIELD_TO_PATH.items() if path is not None
}

_PATH_SEGMENT_RE = re.compile(r"^(?P<name>[a-zA-Z_]\w*)(?:\[(?P<index>\d+)\])?$")


class Msg(BaseModel):
    role: str
    content: str
    seq: int


class ConversationState(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    conversation_id: UUID
    messages: list[Msg] = Field(default_factory=list)
    detected_profile: str | None = None
    detected_profile_confidence: float | None = None
    profile_questions: list[str] = Field(default_factory=list)
    current_question_index: int = 0
    prior_schema: dict[str, Any] = Field(default_factory=dict)
    last_user_message: str | None = None
    status: Literal["active", "finalized", "failed"] = "active"
    router_session: RouterAdapterSession | None = None
    router_rationale: str | None = None
    assistant_reply: str | None = None
    suggested_answers: list[str] = Field(default_factory=list)
    new_schema: dict[str, Any] | None = None
    extraction_error: str | None = None
    retry_current_question: bool = False


def question_to_schema_path(field_name: str) -> str | None:
    if field_name in PATH_TO_FIELD:
        return field_name
    return FIELD_TO_PATH.get(field_name)


def field_name_for_path(path: str) -> str | None:
    return PATH_TO_FIELD.get(path)


def get_schema_path_value(schema: Mapping[str, Any] | None, path: str) -> Any | None:
    if not schema:
        return None

    current: Any = schema
    for raw_segment in path.split("."):
        match = _PATH_SEGMENT_RE.match(raw_segment)
        if match is None:
            raise ValueError(f"Unsupported schema path segment: {raw_segment!r}")

        name = match.group("name")
        index_text = match.group("index")

        if not isinstance(current, Mapping):
            return None
        current = current.get(name)

        if index_text is None:
            continue

        if not isinstance(current, list):
            return None

        index = int(index_text)
        if index >= len(current):
            return None

        current = current[index]

    return current


def is_schema_path_filled(schema: Mapping[str, Any] | None, path: str) -> bool:
    value = get_schema_path_value(schema, path)
    if value is None:
        return False

    if isinstance(value, Mapping) and "value" in value:
        return value.get("value") is not None

    return True


__all__ = [
    "ConversationState",
    "FIELD_TO_PATH",
    "Msg",
    "field_name_for_path",
    "get_schema_path_value",
    "is_schema_path_filled",
    "question_to_schema_path",
]
