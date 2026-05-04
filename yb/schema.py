from datetime import date
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

FieldSource = Literal["web", "user", "either"]
Action = Literal["search", "reflect", "ask_user", "finish"]
Confidence = Literal["low", "medium", "high"]
Status = Literal["running", "awaiting_user", "done", "aborted"]


class BusinessIdea(BaseModel):
    model_config = ConfigDict(frozen=True)

    description: str
    location: str
    currency: str = Field(..., min_length=3, max_length=3, description="ISO 4217 code")
    target_audience: str | None = None
    capex_budget_cap: float | None = None
    time_horizon_months: int = 12
    constraints: list[str] = Field(default_factory=list)
    today: date
    language: str = "en"


class FieldEvidence(BaseModel):
    value: float
    unit: str | None = None
    source_url: str | None = None
    source_date: date | None = None
    confidence: Confidence = "medium"
    note: str | None = None


class BusinessPlan(BaseModel):
    """Raw inputs the ReAct loop fills. Derived metrics are computed downstream."""

    unit_price: FieldEvidence | None = Field(default=None, json_schema_extra={"source": "web"})
    cogs_per_unit: FieldEvidence | None = Field(default=None, json_schema_extra={"source": "web"})
    expected_monthly_volume: FieldEvidence | None = Field(
        default=None, json_schema_extra={"source": "web"}
    )
    monthly_fixed_costs: FieldEvidence | None = Field(
        default=None, json_schema_extra={"source": "web"}
    )
    initial_capex: FieldEvidence | None = Field(
        default=None, json_schema_extra={"source": "either"}
    )

    def missing(self) -> list[str]:
        return [name for name in self.model_fields if getattr(self, name) is None]

    @classmethod
    def field_source(cls, name: str) -> FieldSource:
        info = cls.model_fields[name]
        extra = info.json_schema_extra or {}
        return extra.get("source", "web") if isinstance(extra, dict) else "web"  # type: ignore[return-value]

    @classmethod
    def all_fields(cls) -> list[str]:
        return list(cls.model_fields.keys())


class Attempt(BaseModel):
    iteration: int
    action: Literal["search", "ask_user", "reflect"]
    target_field: str | None = None
    query_or_question: str | None = None
    outcome: Literal["filled", "no_data", "low_confidence", "user_pending", "noted"]
    note: str | None = None


class SearchHit(BaseModel):
    title: str
    url: str
    content: str
    published_date: str | None = None
    score: float | None = None


class SearchResult(BaseModel):
    query: str
    time_range: str | None = None
    hits: list[SearchHit] = Field(default_factory=list)

    def render(self) -> str:
        if not self.hits:
            return f"(no results for query: {self.query!r})"
        lines = [f"Query: {self.query} (time_range={self.time_range or 'none'})"]
        for i, h in enumerate(self.hits, 1):
            date_str = f" [{h.published_date}]" if h.published_date else ""
            lines.append(f"{i}. {h.title}{date_str}\n   {h.url}\n   {h.content}")
        return "\n".join(lines)


class PlannerDecision(BaseModel):
    action: Action
    target_field: str | None = Field(
        default=None, description="One of BusinessPlan field names; required for search/ask_user"
    )
    search_query: str | None = Field(default=None, description="Required when action=search")
    user_question: str | None = Field(default=None, description="Required when action=ask_user")
    reasoning: str = Field(
        default="",
        description="One sentence on why this action — diagnostic only, safe to leave empty",
    )

    @model_validator(mode="after")
    def _check_required(self) -> "PlannerDecision":
        if self.action == "search":
            if not self.search_query or not self.target_field:
                raise ValueError("action=search requires both search_query and target_field")
        elif self.action == "ask_user":
            if not self.user_question or not self.target_field:
                raise ValueError("action=ask_user requires both user_question and target_field")
        return self


class State(TypedDict):
    idea: BusinessIdea
    plan: BusinessPlan
    decision: PlannerDecision | None
    last_observation: SearchResult | None
    last_user_answer: str | None
    notes: list[str]
    attempts: dict[str, list[Attempt]]
    iterations: int
    status: Status
