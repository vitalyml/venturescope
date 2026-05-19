"""Minimal smoke tests for venturescope.search.engine.GoogleAdkSearch.

Full integration of grounded_search requires a live google-genai client
and is exercised by the eval regression suite (gated by env var).
"""

from __future__ import annotations

import pytest


def test_module_imports() -> None:
    from venturescope.search.engine import GoogleAdkSearch, GroundedResult

    assert callable(GoogleAdkSearch)
    assert GroundedResult is not None


def test_construction_requires_genai() -> None:
    # Constructor lazily imports google-genai. Without google-genai it
    # raises GeminiUnavailableError; with it, construction succeeds even
    # with a fake API key (real failure happens only at request time).
    from venturescope.llm.gemini_client import GeminiUnavailableError
    from venturescope.search.engine import GoogleAdkSearch

    try:
        adk = GoogleAdkSearch(model="gemini-2.5-flash", api_keys=["fake"])
    except GeminiUnavailableError:
        pytest.skip("google-genai not installed in this environment")

    assert adk.model == "gemini-2.5-flash"
