"""Tests for venturescope.search.cache key building and lookup shape.

Tests that exercise the actual Postgres roundtrip belong elsewhere
(they need a live DB); here we cover the deterministic key contract
and the CacheLookupResult discriminator that the orchestrator branches
on.
"""

from __future__ import annotations

from venturescope.search.cache import CacheLookupResult, build_cache_key


class TestBuildCacheKey:
    def test_deterministic(self) -> None:
        k1 = build_cache_key(
            query="monthly rent London cafe",
            measurement_spec="GBP/month including utilities",
            location="London, UK",
            currency="GBP",
        )
        k2 = build_cache_key(
            query="monthly rent London cafe",
            measurement_spec="GBP/month including utilities",
            location="London, UK",
            currency="GBP",
        )
        assert k1 == k2
        # sha256 hex is 64 chars.
        assert len(k1) == 64

    def test_normalises_whitespace_and_case(self) -> None:
        # location + currency are lowercased; measurement_spec=None ≡ "".
        a = build_cache_key(
            query="monthly rent",
            measurement_spec=None,
            location="London, UK",
            currency="GBP",
        )
        b = build_cache_key(
            query="monthly rent",
            measurement_spec="",
            location="london, uk",
            currency="gbp",
        )
        assert a == b

    def test_distinguishes_location(self) -> None:
        # Same query, different location → different cache entry.
        london = build_cache_key(
            query="monthly rent for cafe",
            measurement_spec=None,
            location="London",
            currency="GBP",
        )
        moscow = build_cache_key(
            query="monthly rent for cafe",
            measurement_spec=None,
            location="Moscow",
            currency="GBP",
        )
        assert london != moscow

    def test_distinguishes_currency(self) -> None:
        gbp = build_cache_key(
            query="monthly rent",
            measurement_spec=None,
            location="London",
            currency="GBP",
        )
        eur = build_cache_key(
            query="monthly rent",
            measurement_spec=None,
            location="London",
            currency="EUR",
        )
        assert gbp != eur


class TestCacheLookupResult:
    def test_miss(self) -> None:
        result = CacheLookupResult(hit=False, evidence=None)
        assert not result.hit
        assert result.evidence is None

    def test_negative_hit(self) -> None:
        # hit=True, evidence=None ≡ "we looked, nothing useful — don't retry"
        result = CacheLookupResult(hit=True, evidence=None)
        assert result.hit
        assert result.evidence is None

    def test_frozen(self) -> None:
        import dataclasses

        result = CacheLookupResult(hit=False, evidence=None)
        with __import__("pytest").raises(dataclasses.FrozenInstanceError):
            result.hit = True  # type: ignore[misc]
