"""Tests for PromptBuilder and build_question_text."""

from __future__ import annotations

import re

import pytest

from venturescope.conversation.state import field_name_for_path
from venturescope.extraction.models import ExtractionRequest
from venturescope.extraction.prompts import PromptBuilder, build_question_text
from venturescope.schema.profiles import load_profile

_PROFILE_NAMES = [
    "generic",
    "marketplace_platform",
    "project_contract",
    "subscription_recurring",
    "transactional_retail",
    "unit_production",
]

_KNOWN_FIELDS = [
    "price_per_unit",
    "units_per_month_initial",
    "variable_cost_per_unit",
    "monthly_churn_rate",
    "acquisition_cost_per_customer",
    "opex_salaries_monthly",
    "opex_rent_utilities_monthly",
    "capex_initial",
    "founding_capital",
    "team_size",
    "customer_segment",
    "gross_margin_target",
    "cash_gap_days",
    "inventory_turnover_ratio",
]

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


@pytest.mark.parametrize("field_name", _KNOWN_FIELDS)
def test_build_question_text_renders_known_field(field_name: str) -> None:
    profile = load_profile("generic")
    text = build_question_text(profile, field_name)
    assert text
    assert isinstance(text, str)


def test_build_question_text_uses_profile_terminology() -> None:
    profile = load_profile("subscription_recurring")
    text = build_question_text(profile, "price_per_unit")
    expected_term = profile["terminology"]["price_per_unit"]
    assert expected_term in text


def test_build_question_text_unknown_field_uses_generic_fallback() -> None:
    profile = load_profile("generic")
    text = build_question_text(profile, "not_a_real_field")
    assert text == 'Please provide the value for "not_a_real_field".'


def test_build_question_text_unknown_field_uses_terminology_when_present() -> None:
    profile = {"terminology": {"mystery_field": "special metric"}}
    text = build_question_text(profile, "mystery_field")
    assert text == 'Please provide the value for "special metric".'


def test_questions_are_english() -> None:
    for profile_name in _PROFILE_NAMES:
        profile = load_profile(profile_name)
        for path in profile.get("suggested_question_order", []):
            field_name = field_name_for_path(path) or path
            rendered = build_question_text(profile, field_name)
            assert rendered
            assert not _CYRILLIC_RE.search(rendered)


def test_question_coverage_spans_all_profiles() -> None:
    seen_fields: set[str] = set()
    for profile_name in _PROFILE_NAMES:
        profile = load_profile(profile_name)
        for path in profile.get("suggested_question_order", []):
            field_name = field_name_for_path(path) or path
            seen_fields.add(field_name)
            text = build_question_text(profile, field_name)
            assert text

    expected_union = {
        "acquisition_cost_per_customer",
        "capex_initial",
        "cash_gap_days",
        "founding_capital",
        "gross_margin_target",
        "monthly_churn_rate",
        "opex_rent_utilities_monthly",
        "opex_salaries_monthly",
        "price_per_unit",
        "team_size",
        "units_per_month_initial",
        "variable_cost_per_unit",
    }
    assert seen_fields == expected_union


def test_build_extraction_prompt_returns_system_and_user_messages() -> None:
    builder = PromptBuilder()
    request = ExtractionRequest(
        idea_text="Sell handmade candles online.",
        profile_name="generic",
        prior_schema={"core": {"team_size": {"value": 2}}},
    )
    messages = builder.build_extraction_prompt(request)

    assert [m["role"] for m in messages] == ["system", "user"]
    assert "BusinessSchema" in messages[0]["content"]
    assert "1500000" in messages[0]["content"]
    assert "handmade candles" in messages[1]["content"]
    assert "team_size" in messages[1]["content"]


def test_build_extraction_prompt_includes_focus_field_when_present() -> None:
    builder = PromptBuilder()
    with_focus = builder.build_extraction_prompt(
        ExtractionRequest(
            idea_text="idea",
            profile_name="generic",
            focus_field="price_per_unit",
        )
    )
    without_focus = builder.build_extraction_prompt(
        ExtractionRequest(idea_text="idea", profile_name="generic")
    )
    assert "price_per_unit" in with_focus[1]["content"]
    assert "price_per_unit" not in without_focus[1]["content"]


def test_extraction_prompt_is_english_only() -> None:
    builder = PromptBuilder()
    messages = builder.build_extraction_prompt(
        ExtractionRequest(idea_text="idea", profile_name="generic")
    )
    for message in messages:
        assert not _CYRILLIC_RE.search(message["content"])
