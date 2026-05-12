from __future__ import annotations

from datetime import date

import pytest

from venturescope.llm.errors import LLMInvalidOutputError
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.planner.query_builder import (
    _clean_output,
    _looks_monetary,
    build_query_builder_prompts,
    refine_search_query,
)
from venturescope.planner.schema import BusinessIdea


def _idea() -> BusinessIdea:
    return BusinessIdea(
        description="Monthly coffee delivery subscription for office teams",
        location="Serbia",
        currency="EUR",
        today=date(2026, 5, 12),
    )


def test_clean_output_strips_labels_quotes_and_collapses_whitespace() -> None:
    assert _clean_output('"  monthly office rent EUR  "') == "monthly office rent EUR"
    assert _clean_output("Search query: B2B SaaS CAC USD\n") == "B2B SaaS CAC USD"
    assert _clean_output("\n\n  Query — coffee subscription Serbia  ") == (
        "coffee subscription Serbia"
    )
    # Multiline + tabs collapse to single spaces
    assert _clean_output("foo\n\tbar\n   baz") == "foo bar baz"


def test_looks_monetary_classifies_cost_fields_and_skips_rates() -> None:
    assert _looks_monetary(
        "customer_dynamics.acquisition_cost_per_customer",
        "acquisition_cost_per_customer",
    )
    assert _looks_monetary("core.opex_salaries_monthly", "opex_salaries_monthly")
    assert _looks_monetary("revenue_streams[0].price_per_unit", "price_per_unit")
    # Churn / generic rates are NOT treated as monetary (no spurious currency anchor)
    assert not _looks_monetary("customer_dynamics.monthly_churn_rate", "monthly_churn_rate")
    assert not _looks_monetary(
        "revenue_streams[0].units_per_month_initial", "units_per_month_initial"
    )


def test_build_prompts_inject_constraints_and_prior_queries() -> None:
    system, user = build_query_builder_prompts(
        idea=_idea(),
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        target_component=None,
        proposed_query="customer acquisition cost ...",
        prior_queries=["old query 1", "old query 2"],
    )
    assert "Serbia" in system
    assert "EUR" in system  # monetary anchor inserted
    assert "single line" in system.lower() or "Single line" in system
    assert "old query 1" in user
    assert "old query 2" in user
    # Prior queries should appear under a do-not-repeat instruction
    assert "do NOT repeat" in user.lower() or "do not repeat" in user.lower()


def test_build_prompts_skip_currency_for_non_monetary_field() -> None:
    system, _ = build_query_builder_prompts(
        idea=_idea(),
        target_field="customer_dynamics.monthly_churn_rate",
        target_field_short="monthly_churn_rate",
        target_component=None,
        proposed_query="monthly churn rate",
        prior_queries=[],
    )
    assert "Include the currency code" not in system


def test_refine_search_query_uses_llm_output() -> None:
    fake = FakeLLMClient(text_responses=['"B2B coffee subscription CAC Serbia EUR"\n'])
    out = refine_search_query(
        llm=fake,
        idea=_idea(),
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        target_component=None,
        proposed_query="customer acquisition cost ...",
        prior_queries=[],
    )
    assert out == "B2B coffee subscription CAC Serbia EUR"


def test_refine_search_query_truncates_to_max_words() -> None:
    long = " ".join(["word"] * 50)
    fake = FakeLLMClient(text_responses=[long])
    out = refine_search_query(
        llm=fake,
        idea=_idea(),
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        target_component=None,
        proposed_query="salary",
        prior_queries=[],
    )
    assert len(out.split()) == 25


def test_refine_search_query_falls_back_on_llm_error() -> None:
    class ErroringClient(FakeLLMClient):
        def complete(self, system: str, user: str, *, temperature: float = 0.2) -> str:
            raise LLMInvalidOutputError("boom")

    out = refine_search_query(
        llm=ErroringClient(),
        idea=_idea(),
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        target_component=None,
        proposed_query="\nmonthly\noperations\nsalary  cost  Serbia  EUR\n",
        prior_queries=[],
    )
    # Fallback path still cleans whitespace from the planner's draft.
    assert out == "monthly operations salary cost Serbia EUR"


def test_refine_search_query_falls_back_on_empty_output() -> None:
    fake = FakeLLMClient(text_responses=["   \n\n  "])
    out = refine_search_query(
        llm=fake,
        idea=_idea(),
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        target_component=None,
        proposed_query="salary cost",
        prior_queries=[],
    )
    assert out == "salary cost"


def test_build_prompts_omit_prior_block_when_empty() -> None:
    _, user = build_query_builder_prompts(
        idea=_idea(),
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        target_component=None,
        proposed_query="salary",
        prior_queries=[],
    )
    assert "Previous queries already attempted" not in user


@pytest.mark.parametrize(
    "component, expected_in_user",
    [(None, False), ("platform_fee_pct", True)],
)
def test_build_prompts_include_component_when_present(
    component: str | None, expected_in_user: bool
) -> None:
    _, user = build_query_builder_prompts(
        idea=_idea(),
        target_field="revenue_streams[0].variable_cost_per_unit",
        target_field_short="variable_cost_per_unit",
        target_component=component,
        proposed_query="commission",
        prior_queries=[],
    )
    if expected_in_user:
        assert "platform_fee_pct" in user
    else:
        assert "component" not in user.lower() or "platform_fee_pct" not in user
