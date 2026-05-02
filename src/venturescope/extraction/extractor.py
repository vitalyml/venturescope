"""LLM-driven BusinessSchema extractor with deep-merge and revalidation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, ValidationError

from venturescope.extraction.errors import ExtractionError
from venturescope.extraction.merge import deep_merge
from venturescope.extraction.models import ExtractionRequest, ExtractionResult
from venturescope.extraction.prompts import PromptBuilder
from venturescope.llm.client import LLMClient
from venturescope.llm.errors import LLMInvalidOutputError
from venturescope.schema.business import BusinessSchema


class _LLMExtractionResponse(BaseModel):
    partial_schema: dict[str, Any] = Field(default_factory=dict)
    extraction_notes: str = ""
    confidence: float = 0.0


class BusinessSchemaExtractor:
    def __init__(
        self,
        llm: LLMClient,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self._llm = llm
        self._prompt_builder = prompt_builder or PromptBuilder()

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        messages = self._prompt_builder.build_extraction_prompt(request)
        system_prompt = ""
        user_prompt = ""
        for message in messages:
            role = message.get("role")
            content = message.get("content", "")
            if role == "system":
                system_prompt = content
            elif role == "user":
                user_prompt = content

        try:
            response = self._llm.structured(
                system_prompt,
                user_prompt,
                _LLMExtractionResponse,
                temperature=0.0,
            )
        except LLMInvalidOutputError as exc:
            raise ExtractionError(f"LLM produced invalid structured output: {exc}") from exc

        partial = response.partial_schema or {}
        if not isinstance(partial, dict):
            raise ExtractionError(
                f"Expected partial_schema to be a dict, got {type(partial).__name__}"
            )

        try:
            merged = deep_merge(request.prior_schema or {}, partial)
        except (TypeError, ValueError) as exc:
            raise ExtractionError(f"Deep merge failed: {exc}") from exc

        try:
            BusinessSchema(**merged)
        except ValidationError as exc:
            raise ExtractionError(f"Merged schema failed validation: {exc}") from exc

        return ExtractionResult(
            partial_schema=merged,
            extraction_notes=response.extraction_notes,
            confidence=response.confidence,
        )
