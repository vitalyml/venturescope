"""Shared fixtures for tests/search/."""

from __future__ import annotations

from datetime import date

import pytest

from venturescope.planner.schema import BusinessIdea
from venturescope.search.config import SearchSettings


@pytest.fixture
def idea() -> BusinessIdea:
    """A neutral business idea used by most tests."""
    return BusinessIdea(
        description="A premium coffee shop chain in central London",
        location="London, UK",
        currency="GBP",
        today=date(2026, 5, 19),
    )


@pytest.fixture
def settings_no_cache() -> SearchSettings:
    """SearchSettings with the Postgres cache disabled.

    Most tests do not exercise the cache; disabling it removes the
    need for a DB fixture. Cache-specific tests build their own
    SearchSettings.
    """
    return SearchSettings(enable_cache=False)
