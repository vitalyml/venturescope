from __future__ import annotations

from datetime import date
from typing import Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from venturescope.contracts.field_docs import ContributingSource
from venturescope.contracts.parameters import Formula
from venturescope.schema.base import SourceType

FieldSource = Literal["web", "user", "either"]
Action = Literal["search", "reflect", "ask_user", "calculate", "finish"]
Confidence = Literal["low", "medium", "high"]
Status = Literal["running", "awaiting_user", "done", "aborted"]
BusinessTier = Literal["indie", "smb", "enterprise"]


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
    business_tier: BusinessTier | None = None
    """User-declared tier of the business: indie (solo / MVP / bootstrap),
    smb (small business / small team / funded startup), or enterprise (mature
    company / large team). Drives provider-tier scope in search prompts so the
    subagent doesn't quote enterprise-agency pricing for an MVP, or freelance
    pricing for an enterprise. Asked as a gating question right after region
    and currency. ``None`` means tier is unknown — prompts should fall back to
    a neutral instruction rather than guessing."""


class FieldEvidence(BaseModel):
    value: str | float | int | None = None
    unit: str | None = None
    source: SourceType = SourceType.USER
    source_url: str | None = None
    source_date: date | None = None
    confidence: Confidence = "medium"
    note: str | None = None
    # Extended fields populated by the new search subagent (MR1+).
    # Optional defaults keep existing constructor call-sites and serialized
    # checkpoints binary-compatible.
    quote: str | None = None
    aggregation: Literal["single", "average"] = "single"
    averaged_from_count: int = 1
    contributing_sources: list[ContributingSource] = Field(default_factory=list)
    # ADR-0006 §E: Level-2 формула, если search-агент посчитал значение
    # через ``compute`` (rent = area × price_per_sqm, salary = gross × (1+tax)).
    # ``None`` — значение атомарное, без формулы. Дальше планер кладёт это
    # на ``AtomicParameter.formula`` соответствующего Parameter/ParameterComponent.value.
    formula: Formula | None = None


class Attempt(BaseModel):
    iteration: int
    action: Literal["search", "ask_user", "reflect", "calculate"]
    target_field: str | None = None
    target_component: str | None = None
    query_or_question: str | None = None
    outcome: Literal["filled", "no_data", "low_confidence", "user_pending", "noted"]
    note: str | None = None
    source_urls: list[str] = Field(default_factory=list)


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
    # Source URLs surfaced by the backend (e.g. ADK grounding URLs) that are
    # safe to show the user even when content was not crawled. Used purely for
    # attribution; observer prompts still read content from ``hits``.
    grounding_urls: list[str] = Field(default_factory=list)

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
        default=None,
        description=(
            "BusinessSchema dotted path (e.g. 'revenue_streams[0].price_per_unit'); "
            "required for search/ask_user"
        ),
    )
    target_component: str | None = Field(
        default=None,
        description="Optional acquisition component key inside the target field.",
    )
    search_query: str | None = Field(default=None, description="Required when action=search")
    user_question: str | None = Field(default=None, description="Required when action=ask_user")
    reasoning: str = Field(
        default="",
        description="One sentence on why this action — diagnostic only, safe to leave empty",
    )
    suggested_answers: list[str] = Field(
        default_factory=list,
        max_length=6,
        description=(
            "Optional clickable suggestions for ask_user actions; planner may emit empty list"
        ),
    )

    @model_validator(mode="after")
    def _check_required(self) -> PlannerDecision:
        if self.action == "search":
            if not self.search_query or not self.target_field:
                raise ValueError("action=search requires both search_query and target_field")
        elif self.action == "ask_user":
            if not self.user_question or not self.target_field:
                raise ValueError("action=ask_user requires both user_question and target_field")
        return self


class State(TypedDict):
    idea: BusinessIdea
    schema: dict[str, Any]
    profile_name: str
    terminology: dict[str, str]
    critical_parameters: list[str]
    static_field_acquisition: dict[str, dict[str, Any]]
    dynamic_decompositions: dict[str, list[dict[str, Any]]]
    decision: PlannerDecision | None
    last_observation: SearchResult | None
    last_user_answer: str | None
    notes: list[str]
    attempts: dict[str, list[Attempt]]
    calculation_attempts: int
    last_calculation_status: str | None
    last_calculation_errors: list[str]
    iterations: int
    status: Status
    decision_origin: NotRequired[Literal["deterministic", "llm", "llm_error"] | None]
    normalized_target: NotRequired[str | None]


class PlannerState(BaseModel):
    """Pydantic mirror of the State TypedDict for serializer registration."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    idea: BusinessIdea
    schema_: dict[str, Any] = Field(default_factory=dict, alias="schema")
    profile_name: str = ""
    terminology: dict[str, str] = Field(default_factory=dict)
    critical_parameters: list[str] = Field(default_factory=list)
    static_field_acquisition: dict[str, dict[str, Any]] = Field(default_factory=dict)
    dynamic_decompositions: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    decision: PlannerDecision | None = None
    last_observation: SearchResult | None = None
    last_user_answer: str | None = None
    notes: list[str] = Field(default_factory=list)
    attempts: dict[str, list[Attempt]] = Field(default_factory=dict)
    calculation_attempts: int = 0
    last_calculation_status: str | None = None
    last_calculation_errors: list[str] = Field(default_factory=list)
    iterations: int = 0
    status: Status = "running"
    decision_origin: Literal["deterministic", "llm", "llm_error"] | None = Field(default=None)
