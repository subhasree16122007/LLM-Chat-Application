"""Internal data models for chat messages, generation settings, and API results."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4
from pydantic import BaseModel, Field, field_validator, model_validator

from src.config import (
    DEFAULT_MAX_HISTORY_TURNS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MODEL_ID,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    SUPPORTED_MODELS,
)

MessageRole = Literal["system", "user", "assistant"]


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatMessage(BaseModel):
    """Represents a single system, user, or assistant turn in conversation history."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    role: MessageRole
    content: str
    timestamp: str = Field(default_factory=_utc_now_iso)
    model: str | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    structured_data: dict[str, Any] | None = None
    latency_ms: int | None = Field(default=None, ge=0)
    is_error: bool = False

    @field_validator("estimated_cost_usd")
    @classmethod
    def _validate_cost_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("estimated_cost_usd must be a finite number.")
        return value


class ModelParameters(BaseModel):
    """Validated generation parameters controlled from the Streamlit sidebar."""

    model: str = DEFAULT_MODEL_ID
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    top_p: float = Field(default=DEFAULT_TOP_P, ge=0.0, le=1.0)
    max_output_tokens: int = Field(default=DEFAULT_MAX_OUTPUT_TOKENS, ge=64, le=8192)
    stream: bool = True
    structured_output: bool = False
    max_history_turns: int = Field(default=DEFAULT_MAX_HISTORY_TURNS, ge=1, le=50)

    @field_validator("model")
    @classmethod
    def _validate_supported_model(cls, value: str) -> str:
        if value not in SUPPORTED_MODELS:
            supported = ", ".join(SUPPORTED_MODELS.keys())
            raise ValueError(f"Unsupported model '{value}'. Choose one of: {supported}")
        return value

    @field_validator("temperature", "top_p")
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Parameter must be a finite floating-point number.")
        return value

    @model_validator(mode="after")
    def _validate_model_token_limit(self) -> ModelParameters:
        limit = SUPPORTED_MODELS[self.model].max_output_tokens_limit
        if self.max_output_tokens > limit:
            raise ValueError(
                f"max_output_tokens ({self.max_output_tokens}) exceeds limit ({limit}) for {self.model}."
            )
        return self


class TokenUsage(BaseModel):
    """Token counts reported by the Gemini API."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _ensure_total_tokens(self) -> TokenUsage:
        if self.total_tokens == 0 and (self.input_tokens > 0 or self.output_tokens > 0):
            self.total_tokens = self.input_tokens + self.output_tokens
        return self


class LLMResult(BaseModel):
    """Normalized outcome of an LLM call, covering both success and handled failures."""

    text: str = ""
    structured_data: dict[str, Any] | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""
    latency_ms: int = Field(default=0, ge=0)
    error_message: str | None = None
    error_code: int | str | None = None

    @property
    def is_success(self) -> bool:
        """Return True when the request completed without an error."""
        return self.error_message is None
