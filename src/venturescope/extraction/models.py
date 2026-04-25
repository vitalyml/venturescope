"""Pydantic models for extraction inputs and outputs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ExtractionRequest(BaseModel):
    idea_text: str
    profile_name: str
    focus_field: str | None = None
    prior_schema: dict[str, Any] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    partial_schema: dict[str, Any] = Field(default_factory=dict)
    extraction_notes: str = ""
    confidence: float = 0.0
