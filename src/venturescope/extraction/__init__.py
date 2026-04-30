"""BusinessSchema extraction package.

Provides deterministic deep-merge semantics plus an LLM-backed extractor that
produces partial :class:`BusinessSchema`-shaped payloads, merges them into a
prior schema, and re-validates the result.
"""

from __future__ import annotations

from venturescope.extraction.errors import ExtractionError
from venturescope.extraction.extractor import BusinessSchemaExtractor
from venturescope.extraction.merge import deep_merge
from venturescope.extraction.models import ExtractionRequest, ExtractionResult
from venturescope.extraction.prompts import PromptBuilder

__all__ = [
    "BusinessSchemaExtractor",
    "ExtractionError",
    "ExtractionRequest",
    "ExtractionResult",
    "PromptBuilder",
    "deep_merge",
]
