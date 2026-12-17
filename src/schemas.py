"""Pydantic schemas for Gemini Structured Response mode."""

from __future__ import annotations

import re
from typing import Any, Literal
from pydantic import BaseModel, Field, ValidationError, field_validator

ConfidenceLevel = Literal["high", "medium", "low"]

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


class StructuredResponse(BaseModel):
    """Schema enforced when Structured Response mode is enabled in the UI."""

    summary: str = Field(
        ...,
        min_length=1,
        description="A concise 1-2 sentence executive answer to the user's prompt.",
    )
    detailed_answer: str = Field(
        ...,
        min_length=1,
        description="Clear, well-formatted Markdown explanation addressing the prompt.",
    )
    key_points: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Up to 6 concise bullet takeaways.",
    )
    category: str = Field(
        default="general",
        description="Short topic label such as coding, conceptual, analysis, or general.",
    )
    confidence: ConfidenceLevel = Field(
        default="medium",
        description="Model confidence level: high, medium, or low.",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 relevant follow-up questions the user might ask next.",
    )

    @field_validator("summary", "detailed_answer")
    @classmethod
    def _strip_and_require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace-only.")
        return cleaned

    @field_validator("category")
    @classmethod
    def _normalize_category(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned if cleaned else "general"

    @field_validator("key_points", "follow_up_questions", mode="before")
    @classmethod
    def _clean_string_list(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [item.strip() for item in value if isinstance(item, str) and item.strip()]
        return value


def _strip_json_fences(raw_json: str) -> str:
    """Remove optional Markdown ```json code fences surrounding a JSON payload."""
    stripped = raw_json.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def parse_structured_response(raw_json: str) -> StructuredResponse:
    """Validate and parse a raw JSON string into a StructuredResponse instance."""
    if not isinstance(raw_json, str) or not raw_json.strip():
        raise ValueError("Structured output is empty.")

    cleaned_json = _strip_json_fences(raw_json)
    try:
        return StructuredResponse.model_validate_json(cleaned_json)
    except ValidationError as exc:
        raise ValueError(f"Structured output failed schema validation: {exc}") from exc
