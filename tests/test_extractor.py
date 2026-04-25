"""Tests for BusinessSchemaExtractor using FakeLLMClient."""

from __future__ import annotations

import copy

import pytest

from venturescope.extraction import (
    BusinessSchemaExtractor,
    ExtractionError,
    ExtractionRequest,
)
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.schema.business import BusinessSchema


def _empty_prior() -> dict:
    return BusinessSchema.empty().model_dump()


def test_extractor_merges_partial_and_revalidates() -> None:
    prior = _empty_prior()
    partial = {
        "core": {"team_size": {"value": 4, "source": "USER"}},
        "revenue_streams": [{"price_per_unit": {"value": 25, "source": "USER"}}],
    }
    llm = FakeLLMClient(
        structured_responses=[
            {"partial_schema": partial, "extraction_notes": "ok", "confidence": 0.8},
        ]
    )
    extractor = BusinessSchemaExtractor(llm=llm)

    result = extractor.extract(
        ExtractionRequest(
            idea_text="Sell handmade candles.",
            profile_name="generic",
            prior_schema=prior,
        )
    )

    assert result.partial_schema["core"]["team_size"]["value"] == 4
    assert result.partial_schema["revenue_streams"][0]["price_per_unit"]["value"] == 25
    assert result.confidence == 0.8
    assert result.extraction_notes == "ok"


def test_extractor_raises_extraction_error_when_merged_invalid() -> None:
    prior = _empty_prior()
    partial = {"core": {"team_size": {"value": "not-a-number"}}}
    llm = FakeLLMClient(
        structured_responses=[
            {"partial_schema": partial, "extraction_notes": "", "confidence": 0.1},
        ]
    )
    extractor = BusinessSchemaExtractor(llm=llm)

    with pytest.raises(ExtractionError):
        extractor.extract(
            ExtractionRequest(
                idea_text="idea",
                profile_name="generic",
                prior_schema=prior,
            )
        )


def test_extractor_raises_on_unknown_top_level_key() -> None:
    prior = _empty_prior()
    partial = {"bogus": {"x": 1}}
    llm = FakeLLMClient(
        structured_responses=[
            {"partial_schema": partial, "extraction_notes": "", "confidence": 0.0},
        ]
    )
    extractor = BusinessSchemaExtractor(llm=llm)

    with pytest.raises(ExtractionError):
        extractor.extract(
            ExtractionRequest(
                idea_text="idea",
                profile_name="generic",
                prior_schema=prior,
            )
        )


def test_invalid_output_preserves_prior() -> None:
    prior = _empty_prior()
    prior["core"]["team_size"]["value"] = 2
    snapshot = copy.deepcopy(prior)

    llm = FakeLLMClient(
        structured_responses=[
            {
                "partial_schema": {"core": {"team_size": {"value": "not-a-number"}}},
                "extraction_notes": "",
                "confidence": 0.0,
            }
        ]
    )
    extractor = BusinessSchemaExtractor(llm=llm)

    with pytest.raises(ExtractionError):
        extractor.extract(
            ExtractionRequest(
                idea_text="idea",
                profile_name="generic",
                prior_schema=prior,
            )
        )

    assert prior == snapshot


def test_extractor_with_empty_partial_leaves_prior_intact() -> None:
    prior = _empty_prior()
    prior["core"]["team_size"]["value"] = 9
    llm = FakeLLMClient(
        structured_responses=[
            {"partial_schema": {}, "extraction_notes": "", "confidence": 0.0},
        ]
    )
    extractor = BusinessSchemaExtractor(llm=llm)

    result = extractor.extract(
        ExtractionRequest(
            idea_text="idea",
            profile_name="generic",
            prior_schema=prior,
        )
    )

    assert result.partial_schema["core"]["team_size"]["value"] == 9


def test_english_numerics() -> None:
    prior = _empty_prior()
    llm = FakeLLMClient(
        structured_responses=[
            {
                "partial_schema": {
                    "core": {
                        "founding_capital": {"value": 1_500_000, "source": "USER"},
                    }
                },
                "extraction_notes": "",
                "confidence": 0.9,
            },
            {
                "partial_schema": {
                    "revenue_streams": [
                        {"units_per_month_initial": {"value": 200_000, "source": "USER"}},
                    ]
                },
                "extraction_notes": "",
                "confidence": 0.9,
            },
        ]
    )
    extractor = BusinessSchemaExtractor(llm=llm)

    result_a = extractor.extract(
        ExtractionRequest(
            idea_text="Founding capital is $1.5M",
            profile_name="generic",
            prior_schema=prior,
        )
    )
    assert result_a.partial_schema["core"]["founding_capital"]["value"] == 1_500_000

    result_b = extractor.extract(
        ExtractionRequest(
            idea_text="We expect 200k customers",
            profile_name="generic",
            prior_schema=prior,
        )
    )
    assert (
        result_b.partial_schema["revenue_streams"][0]["units_per_month_initial"]["value"] == 200_000
    )
