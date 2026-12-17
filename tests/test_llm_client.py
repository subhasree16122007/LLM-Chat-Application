"""Unit tests for GeminiClient integration, structured output, streaming, and errors."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from src.llm_client import GeminiClient, estimate_result_cost
from src.models import ModelParameters


class _FakeModelsAPI:
    """In-memory stub simulating google-genai client.models."""

    def __init__(self, response: Any = None, stream_chunks: list[Any] | None = None, exc: Exception | None = None) -> None:
        self._response = response
        self._stream_chunks = stream_chunks or []
        self._exc = exc
        self.last_call: dict[str, Any] | None = None

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.last_call = {"model": model, "contents": contents, "config": config}
        if self._exc is not None:
            raise self._exc
        return self._response

    def generate_content_stream(self, *, model: str, contents: Any, config: Any):
        self.last_call = {"model": model, "contents": contents, "config": config}
        if self._exc is not None:
            raise self._exc
        for chunk in self._stream_chunks:
            yield chunk


class _FakeGenAIClient:
    def __init__(self, models_api: _FakeModelsAPI) -> None:
        self.models = models_api


def _usage(prompt: int, candidates: int, thoughts: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
        total_token_count=prompt + candidates + thoughts,
    )


def test_missing_api_key_returns_safe_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    # Prevent load_environment from populating a real key if present in local .env
    monkeypatch.setattr("src.llm_client.load_environment", lambda override=False: False)

    client = GeminiClient()
    ok, msg = client.is_configured()
    assert ok is False
    assert "GEMINI_API_KEY" in msg

    result = client.generate_reply("Hello", ModelParameters(stream=False))
    assert result.is_success is False
    assert result.error_code == "VALIDATION_ERROR"
    assert "GEMINI_API_KEY" in (result.error_message or "")


def test_generate_reply_standard_success() -> None:
    fake_response = SimpleNamespace(
        text="Gemini response text",
        usage_metadata=_usage(prompt=25, candidates=15),
    )
    models_api = _FakeModelsAPI(response=fake_response)
    client = GeminiClient(client=_FakeGenAIClient(models_api))  # type: ignore[arg-type]

    params = ModelParameters(model="gemini-3.7-flash", temperature=0.3, stream=False)
    result = client.generate_reply("Hi", params, system_prompt="Be helpful.")

    assert result.is_success is True
    assert result.text == "Gemini response text"
    assert result.usage.input_tokens == 25
    assert result.usage.output_tokens == 15
    assert result.usage.total_tokens == 40
    assert estimate_result_cost(result) > 0
    assert models_api.last_call is not None
    assert models_api.last_call["config"].system_instruction == "Be helpful."


def test_generate_reply_structured_output_success() -> None:
    payload = {
        "summary": "Asyncio enables concurrent I/O.",
        "detailed_answer": "Use `async def` and `await` for cooperative multitasking.",
        "key_points": ["Single-threaded event loop", "Great for network I/O"],
        "category": "coding",
        "confidence": "high",
        "follow_up_questions": ["When should I use multiprocessing instead?"],
    }
    fake_response = SimpleNamespace(
        text=json.dumps(payload),
        usage_metadata=_usage(prompt=40, candidates=60),
    )
    models_api = _FakeModelsAPI(response=fake_response)
    client = GeminiClient(client=_FakeGenAIClient(models_api))  # type: ignore[arg-type]

    params = ModelParameters(structured_output=True, stream=True)
    result = client.generate_reply("Explain asyncio", params)

    assert result.is_success is True
    assert result.structured_data is not None
    assert result.structured_data["confidence"] == "high"
    assert models_api.last_call["config"].response_mime_type == "application/json"
    assert models_api.last_call["config"].response_json_schema is not None


def test_stream_reply_collects_deltas_and_usage() -> None:
    chunks = [
        SimpleNamespace(text="Hello ", usage_metadata=_usage(prompt=10, candidates=2)),
        SimpleNamespace(text="world!", usage_metadata=_usage(prompt=10, candidates=5)),
    ]
    models_api = _FakeModelsAPI(stream_chunks=chunks)
    client = GeminiClient(client=_FakeGenAIClient(models_api))  # type: ignore[arg-type]

    events = list(client.stream_reply("Say hi", ModelParameters(stream=True)))
    deltas = [e.delta_text for e in events if e.delta_text]
    final_result = events[-1].final_result

    assert "".join(deltas) == "Hello world!"
    assert final_result is not None
    assert final_result.is_success is True
    assert final_result.text == "Hello world!"
    assert final_result.usage.output_tokens == 5


def test_api_error_429_and_401_are_mapped_gracefully() -> None:
    rate_limit_exc = errors.APIError(
        429,
        {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    client_429 = GeminiClient(client=_FakeGenAIClient(_FakeModelsAPI(exc=rate_limit_exc)))  # type: ignore[arg-type]
    res_429 = client_429.generate_reply("Hi", ModelParameters(stream=False))
    assert res_429.is_success is False
    assert res_429.error_code == 429
    assert "Rate limit" in (res_429.error_message or "")

    auth_exc = errors.APIError(
        401,
        {"error": {"code": 401, "message": "API key invalid", "status": "UNAUTHENTICATED"}},
    )
    client_401 = GeminiClient(client=_FakeGenAIClient(_FakeModelsAPI(exc=auth_exc)))  # type: ignore[arg-type]
    res_401 = client_401.generate_reply("Hi", ModelParameters(stream=False))
    assert res_401.is_success is False
    assert res_401.error_code == 401
    assert "Authentication failed" in (res_401.error_message or "")


def test_timeout_error_handled() -> None:
    client = GeminiClient(client=_FakeGenAIClient(_FakeModelsAPI(exc=TimeoutError("timed out"))))  # type: ignore[arg-type]
    res = client.generate_reply("Hi", ModelParameters(stream=False))
    assert res.is_success is False
    assert res.error_code == "TIMEOUT"


def test_connection_probe_returns_ok_with_stub() -> None:
    fake_response = SimpleNamespace(
        text="OK",
        usage_metadata=_usage(prompt=8, candidates=1),
    )
    models_api = _FakeModelsAPI(response=fake_response)
    client = GeminiClient(client=_FakeGenAIClient(models_api))  # type: ignore[arg-type]

    res = client.test_connection()
    assert res.is_success is True
    assert res.text == "OK"
    assert models_api.last_call is not None
    assert models_api.last_call["config"].max_output_tokens == 64
