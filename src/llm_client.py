"""Google Gemini API client wrapper using the official google-genai SDK."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterator

from google import genai
from google.genai import errors, types

from src.config import (
    DEFAULT_MODEL_ID,
    get_api_key,
    load_environment,
    validate_environment,
)
from src.cost_tracker import calculate_cost_usd
from src.models import LLMResult, ModelParameters, TokenUsage
from src.schemas import StructuredResponse, parse_structured_response


@dataclass
class StreamEvent:
    """Represents a single streaming update or terminal result from Gemini."""

    delta_text: str = ""
    final_result: LLMResult | None = None


class GeminiClient:
    """Encapsulates google-genai client initialization, calls, and error handling."""

    def __init__(
        self,
        api_key: str | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self._explicit_api_key = api_key.strip() if api_key else None
        self._injected_client = client
        self._client: genai.Client | None = client
        self._cached_key: str | None = None

    def _resolve_api_key(self) -> str:
        """Load the API key securely from explicit input or environment variables."""
        if self._explicit_api_key:
            return self._explicit_api_key
        load_environment(override=False)
        return get_api_key()

    def is_configured(self) -> tuple[bool, str]:
        """Verify that a client or valid non-placeholder API key is available."""
        if self._injected_client is not None:
            return True, "Injected client configured."
        if self._explicit_api_key:
            return True, "API key configured."
        load_environment(override=False)
        return validate_environment()

    def _get_client(self) -> genai.Client:
        """Return a configured genai.Client, refreshing if the env key changed."""
        if self._injected_client is not None:
            return self._injected_client

        ok, reason = self.is_configured()
        if not ok:
            raise ValueError(reason)

        api_key = self._resolve_api_key()
        if self._client is None or self._cached_key != api_key:
            self._client = genai.Client(api_key=api_key)
            self._cached_key = api_key
        return self._client

    def _build_config(
        self,
        params: ModelParameters,
        system_prompt: str | None = None,
    ) -> types.GenerateContentConfig:
        """Construct GenerateContentConfig from user parameters and optional schema."""
        config_kwargs: dict[str, Any] = {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_output_tokens": params.max_output_tokens,
        }
        if system_prompt and system_prompt.strip():
            config_kwargs["system_instruction"] = system_prompt.strip()

        if params.structured_output:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_json_schema"] = StructuredResponse.model_json_schema()

        return types.GenerateContentConfig(**config_kwargs)

    @staticmethod
    def _extract_usage(response: Any) -> TokenUsage:
        """Safely extract prompt and output token counts from response.usage_metadata."""
        usage_meta = getattr(response, "usage_metadata", None)
        if usage_meta is None:
            return TokenUsage()

        prompt_tokens = getattr(usage_meta, "prompt_token_count", 0) or 0
        candidates_tokens = getattr(usage_meta, "candidates_token_count", 0) or 0
        thoughts_tokens = getattr(usage_meta, "thoughts_token_count", 0) or 0
        output_tokens = candidates_tokens + thoughts_tokens
        total_tokens = getattr(usage_meta, "total_token_count", 0) or (
            prompt_tokens + output_tokens
        )
        return TokenUsage(
            input_tokens=max(0, int(prompt_tokens)),
            output_tokens=max(0, int(output_tokens)),
            total_tokens=max(0, int(total_tokens)),
        )

    @staticmethod
    def _map_exception(exc: Exception) -> tuple[str, int | str | None]:
        """Translate SDK, validation, and network errors into safe user messages."""
        if isinstance(exc, errors.APIError):
            code = getattr(exc, "code", None)
            detail = getattr(exc, "message", None) or str(exc)

            if code in (401, 403):
                return (
                    "Authentication failed (HTTP "
                    f"{code}). Verify that GEMINI_API_KEY in `.env` is valid and active.",
                    code,
                )
            if code == 404:
                return (
                    f"Selected model or endpoint was not found (HTTP 404). {detail}",
                    code,
                )
            if code == 429:
                return (
                    "Rate limit or quota exceeded (HTTP 429). Wait a moment or switch to a lighter model.",
                    code,
                )
            if code in (500, 502, 503, 504):
                return (
                    f"Gemini service is temporarily unavailable (HTTP {code}). Please try again.",
                    code,
                )
            return f"Gemini API error (HTTP {code}): {detail}", code

        if isinstance(exc, ValueError):
            return str(exc), "VALIDATION_ERROR"
        if isinstance(exc, TimeoutError):
            return "The request to Gemini timed out. Please retry.", "TIMEOUT"
        if isinstance(exc, ConnectionError):
            return "Network connection error while reaching the Gemini API.", "CONNECTION_ERROR"

        return f"Unexpected error during Gemini request: {exc}", "UNEXPECTED_ERROR"

    def generate_reply(
        self,
        contents: list[types.Content] | str,
        params: ModelParameters,
        system_prompt: str | None = None,
    ) -> LLMResult:
        """Execute a synchronous non-streaming Gemini generate_content call."""
        started = time.perf_counter()
        try:
            client = self._get_client()
            config = self._build_config(params, system_prompt)
            response = client.models.generate_content(
                model=params.model,
                contents=contents,
                config=config,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            raw_text = (getattr(response, "text", None) or "").strip()
            usage = self._extract_usage(response)

            if params.structured_output:
                structured = parse_structured_response(raw_text)
                return LLMResult(
                    text=structured.summary,
                    structured_data=structured.model_dump(),
                    usage=usage,
                    model=params.model,
                    latency_ms=elapsed_ms,
                )

            if not raw_text:
                return LLMResult(
                    usage=usage,
                    model=params.model,
                    latency_ms=elapsed_ms,
                    error_message="Gemini returned an empty response. Try rephrasing your prompt.",
                    error_code="EMPTY_RESPONSE",
                )

            return LLMResult(
                text=raw_text,
                usage=usage,
                model=params.model,
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            message, code = self._map_exception(exc)
            return LLMResult(
                model=params.model,
                latency_ms=elapsed_ms,
                error_message=message,
                error_code=code,
            )

    def stream_reply(
        self,
        contents: list[types.Content] | str,
        params: ModelParameters,
        system_prompt: str | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream text deltas from Gemini and yield a terminal StreamEvent with usage."""
        # Structured JSON responses must be validated as a complete object.
        if params.structured_output or not params.stream:
            result = self.generate_reply(
                contents=contents,
                params=params,
                system_prompt=system_prompt,
            )
            if result.is_success and result.text and not params.structured_output:
                yield StreamEvent(delta_text=result.text, final_result=result)
            else:
                yield StreamEvent(delta_text="", final_result=result)
            return

        started = time.perf_counter()
        chunks: list[str] = []
        last_usage = TokenUsage()

        try:
            client = self._get_client()
            config = self._build_config(params, system_prompt)
            for chunk in client.models.generate_content_stream(
                model=params.model,
                contents=contents,
                config=config,
            ):
                chunk_usage = self._extract_usage(chunk)
                if chunk_usage.total_tokens > 0 or chunk_usage.input_tokens > 0:
                    last_usage = chunk_usage

                delta = getattr(chunk, "text", None) or ""
                if delta:
                    chunks.append(delta)
                    yield StreamEvent(delta_text=delta)

            elapsed_ms = int((time.perf_counter() - started) * 1000)
            full_text = "".join(chunks).strip()
            if not full_text:
                yield StreamEvent(
                    final_result=LLMResult(
                        usage=last_usage,
                        model=params.model,
                        latency_ms=elapsed_ms,
                        error_message="Gemini returned an empty stream. Try rephrasing your prompt.",
                        error_code="EMPTY_RESPONSE",
                    )
                )
                return

            yield StreamEvent(
                final_result=LLMResult(
                    text=full_text,
                    usage=last_usage,
                    model=params.model,
                    latency_ms=elapsed_ms,
                )
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            message, code = self._map_exception(exc)
            yield StreamEvent(
                final_result=LLMResult(
                    text="".join(chunks),
                    usage=last_usage,
                    model=params.model,
                    latency_ms=elapsed_ms,
                    error_message=message,
                    error_code=code,
                )
            )

    def test_connection(self, model: str = DEFAULT_MODEL_ID) -> LLMResult:
        """Run a minimal, low-token health check against the Gemini API."""
        probe_params = ModelParameters(
            model=model,
            temperature=0.0,
            top_p=1.0,
            max_output_tokens=64,
            stream=False,
            structured_output=False,
        )
        return self.generate_reply(
            contents="Reply with the single word: OK",
            params=probe_params,
            system_prompt="You are a health check responder. Reply concisely.",
        )


def estimate_result_cost(result: LLMResult) -> float:
    """Convenience helper to compute estimated USD cost for an LLMResult."""
    return calculate_cost_usd(
        model_id=result.model,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
    )
