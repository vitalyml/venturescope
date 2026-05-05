from __future__ import annotations

from typing import Protocol

from .schema import SearchResult


class SearchProtocol(Protocol):
    def search(self, query: str, *, location: str | None = None) -> SearchResult: ...


class NoopSearch:
    def search(self, query: str, *, location: str | None = None) -> SearchResult:
        raise NotImplementedError("search not configured")
