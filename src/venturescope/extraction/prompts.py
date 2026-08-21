"""English prompt construction for BusinessSchema extraction."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from venturescope.extraction.models import ExtractionRequest

if TYPE_CHECKING:
    from venturescope.llm.client import LLMClient


def _term(profile: dict[str, Any] | None, field_name: str) -> str:
    if not isinstance(profile, dict):
        return field_name
    terminology = profile.get("terminology") or {}
    if not isinstance(terminology, dict):
        return field_name
    value = terminology.get(field_name, field_name)
    return value if isinstance(value, str) else field_name


def build_question_text(profile: dict[str, Any], field_name: str) -> str:
    term = _term(profile, field_name)

    if field_name == "price_per_unit":
        return f"What is the {term}? Please provide an amount in USD."
    if field_name == "units_per_month_initial":
        return f"How many {term} do you expect to sell in the first month?"
    if field_name == "variable_cost_per_unit":
        return f"What is the {term}? Please provide an amount in USD per unit."
    if field_name == "monthly_churn_rate":
        return (
            f"What {term} do you expect each month? Please provide a fraction, "
            "for example 0.05 for 5%."
        )
    if field_name == "acquisition_cost_per_customer":
        return f"What is the {term}? Please provide an amount in USD."
    if field_name == "opex_salaries_monthly":
        return f"What do you spend per month on {term}? Please provide an amount in USD."
    if field_name == "opex_rent_utilities_monthly":
        return f"What do you spend per month on {term}? Please provide an amount in USD."
    if field_name == "capex_initial":
        return f"What one-time {term} is required to launch? Please provide an amount in USD."
    if field_name == "founding_capital":
        return (
            f"How much {term} is available to start the business? Please provide an amount in USD."
        )
    if field_name == "team_size":
        return f"How many people are on the team today? Please provide a headcount for {term}."
    if field_name == "gross_margin_target":
        return (
            f"What {term} are you aiming for? Please provide a fraction, for example 0.4 for 40%."
        )
    if field_name == "cash_gap_days":
        return (
            f"What is the typical {term} between paying your costs and receiving payment "
            "from customers? Please provide a number of days."
        )
    if field_name == "inventory_turnover_ratio":
        return (
            f"What {term} do you expect? Please provide the number of times inventory is "
            "sold and replaced per year."
        )
    if field_name == "customer_segment":
        return f"Who is the primary {term} you are targeting?"

    return f'Please provide the value for "{term}".'


class PromptBuilder:
    def build_extraction_prompt(self, request: ExtractionRequest) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self._build_system_prompt(request)},
            {"role": "user", "content": self._build_user_prompt(request)},
        ]

    def build_question_text(self, profile: dict[str, Any], field_name: str) -> str:
        return build_question_text(profile, field_name)

    def build_retry_question_text(
        self,
        *,
        llm: LLMClient,
        profile: dict[str, Any],
        field_name: str,
        original_question: str,
        last_user_answer: str | None,
    ) -> str | None:
        """Reword a question after the user's previous answer yielded no usable value.

        Returns a rephrased English question, or ``None`` if the LLM call fails so the
        caller can fall back to the original-question-with-notice behaviour.
        """
        term = _term(profile, field_name)
        system = (
            "You rephrase a single data-collection question for a founder. "
            "The user's previous answer did not contain a usable value for this field. "
            "Reword the question so it does not read as a verbatim repeat: briefly "
            "acknowledge that the previous answer wasn't usable, then ask again more "
            "concretely, clarifying the expected unit or format. Keep it to one or two "
            "sentences, English only. Do not invent example numbers or industry ranges. "
            "Return only the question text."
        )
        user = (
            f"Field: {term}\n"
            f"Original question: {original_question}\n"
            f"User's previous answer: {last_user_answer or '(empty)'}"
        )
        try:
            text = llm.complete(system, user).strip()
        except Exception:
            # Any LLM failure must not break the turn; caller falls back to a notice.
            return None
        return text or None

    @staticmethod
    def _build_system_prompt(request: ExtractionRequest) -> str:
        profile_clause = (
            f" The business follows the '{request.profile_name}' domain profile."
            if request.profile_name
            else ""
        )
        return (
            "You are a business analysis assistant that extracts structured financial and "
            "operational parameters from a founder's description of a business idea."
            + profile_clause
            + " Output only the English `BusinessSchema` field names. Return ONLY a JSON "
            "object that is a partial BusinessSchema: include only the keys you can justify "
            "from the text. Never invent values. For each Parameter, fill the `value` field "
            "in the appropriate units and set `source` to `USER` when the value comes from "
            "the user's description. Leave unknown fields null or omit them. Do not populate "
            "the `computed` field. Do not add commentary outside the JSON. "
            "Numeric normalization examples: `$1.5M = 1500000`, `200k = 200000`, percentages "
            "are fractions (e.g. `5% = 0.05`), `1.2 million = 1200000`."
        )

    @staticmethod
    def _build_user_prompt(request: ExtractionRequest) -> str:
        prior_block = json.dumps(
            request.prior_schema or {}, ensure_ascii=True, sort_keys=True, indent=2
        )
        focus_clause = (
            f"Focus on extracting or refining this field: {request.focus_field}.\n\n"
            if request.focus_field
            else ""
        )
        return (
            f"Profile: {request.profile_name}\n"
            f"{focus_clause}"
            "Idea description:\n"
            f"{request.idea_text.strip()}\n\n"
            "Known prior schema (already-collected parameters; do not overwrite non-null "
            "values unless the user clearly contradicts them):\n"
            f"{prior_block}\n\n"
            "Respond with a JSON object matching the partial BusinessSchema shape."
        )
