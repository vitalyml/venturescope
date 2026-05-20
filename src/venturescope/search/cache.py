"""Postgres-backed cache for ``search_sub_metric`` lookups.

Cache key (deterministic):

    sha256(query|measurement_spec|location|currency).hexdigest()

Note that ``conversation_context`` is NOT in the key — two different
conversations with the same sub-query reuse the cached result. See
``docs/search-integration/plan.md`` (cache cross-conversation row) for
why this is acceptable on MVP and what would re-open it.

A row with ``evidence_json IS NULL`` is a *negative* cache entry: we
looked, found nothing useful, do not repeat the lookup within the TTL
window. Distinguished from a miss via :class:`CacheLookupResult`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from sqlalchemy.orm import Session

from venturescope.db.repositories import SearchCacheRepo
from venturescope.planner.schema import FieldEvidence


def build_cache_key(
    *,
    query: str,
    measurement_spec: str | None,
    location: str,
    currency: str,
) -> str:
    """Produce a deterministic sha256 hex digest from the lookup parameters.

    Normalisation: strip whitespace, lowercase location and currency.
    ``measurement_spec=None`` and ``measurement_spec=""`` collapse to
    the same key so callers don't accidentally double-fill the cache.
    """
    parts = [
        query.strip(),
        (measurement_spec or "").strip(),
        location.strip().lower(),
        currency.strip().lower(),
    ]
    payload = "|".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class CacheLookupResult:
    """Outcome of a cache read.

    ``hit=False`` → cache miss (no row, or row expired by TTL).
    ``hit=True, evidence=None`` → negative cache entry (don't retry).
    ``hit=True, evidence=<FieldEvidence>`` → positive cache hit.
    """

    hit: bool
    evidence: FieldEvidence | None


def lookup(
    session: Session,
    cache_key: str,
    *,
    max_age_days: int = 30,
) -> CacheLookupResult:
    """Read the cache, applying the TTL filter.

    Returns ``CacheLookupResult(hit=False, evidence=None)`` on miss so the
    caller can pattern-match without exception handling.
    """
    row = SearchCacheRepo.get(session, cache_key, max_age_days=max_age_days)
    if row is None:
        return CacheLookupResult(hit=False, evidence=None)
    if row.evidence_json is None:
        return CacheLookupResult(hit=True, evidence=None)
    evidence = FieldEvidence.model_validate(row.evidence_json)
    return CacheLookupResult(hit=True, evidence=evidence)


def store(
    session: Session,
    cache_key: str,
    *,
    query: str,
    measurement_spec: str | None,
    location: str,
    currency: str,
    evidence: FieldEvidence | None,
) -> None:
    """Write or refresh a cache row.

    Pass ``evidence=None`` to record a negative hit. The repository
    upserts on conflict and bumps ``created_at`` so writes extend the
    TTL window — last writer wins on identical keys.
    """
    payload = evidence.model_dump(mode="json") if evidence is not None else None
    SearchCacheRepo.put(
        session,
        cache_key,
        query=query,
        measurement_spec=measurement_spec,
        location=location,
        currency=currency,
        evidence_json=payload,
    )


__all__ = ["CacheLookupResult", "build_cache_key", "lookup", "store"]
