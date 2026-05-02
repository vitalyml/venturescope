"""Typed error hierarchy for the LLM layer."""

from __future__ import annotations


class LLMError(Exception):
    """Base class for all LLM-layer failures."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM call exceeds the configured timeout."""


class LLMInvalidOutputError(LLMError):
    """Raised when the LLM returns output that fails schema validation."""
