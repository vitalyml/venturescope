"""Typed errors raised by the extraction layer."""

from __future__ import annotations


class ExtractionError(Exception):
    """Raised when extraction produces an output that cannot be merged or validated."""
