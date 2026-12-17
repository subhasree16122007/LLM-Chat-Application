"""Stage 1 verification tests for config, environment handling, and data models."""

from __future__ import annotations

from pathlib import Path
import pytest
from pydantic import ValidationError

from src import config
from src.models import ChatMessage, LLMResult, ModelParameters, TokenUsage


def test_supported_models_catalog_not_empty() -> None:
    assert config.DEFAULT_MODEL_ID in config.SUPPORTED_MODELS
    for model_id, spec in config.SUPPORTED_MODELS.items():
        assert spec.model_id == model_id
        assert spec.input_price_per_1m >= 0
        assert spec.output_price_per_1m >= 0
        assert spec.default_max_output_tokens <= spec.max_output_tokens_limit


def test_validate_environment_missing_or_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    ok, msg = config.validate_environment()
    assert ok is False
    assert "GEMINI_API_KEY" in msg

    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    ok, _ = config.validate_environment()
    assert ok is False

    monkeypatch.setenv("GEMINI_API_KEY", "test-valid-looking-key")
    ok, msg = config.validate_environment()
    assert ok is True
    assert "configured" in msg.lower()


def test_get_default_model_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_DEFAULT_MODEL", "non-existent-model")
    assert config.get_default_model() == config.DEFAULT_MODEL_ID

    monkeypatch.setenv("GEMINI_DEFAULT_MODEL", "gemini-2.5-flash")
    assert config.get_default_model() == "gemini-2.5-flash"


def test_get_session_budget_handles_invalid_and_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    for invalid in ["not-a-number", "-5", "0", "nan", "inf"]:
        monkeypatch.setenv("SESSION_BUDGET_USD", invalid)
        assert config.get_session_budget() == config.DEFAULT_SESSION_BUDGET_USD

    monkeypatch.setenv("SESSION_BUDGET_USD", "2.50")
    assert config.get_session_budget() == 2.50


def test_model_parameters_validation() -> None:
    params = ModelParameters()
    assert params.model == config.DEFAULT_MODEL_ID

    with pytest.raises(ValidationError):
        ModelParameters(model="gemini-1.5-pro")

    with pytest.raises(ValidationError):
        ModelParameters(temperature=2.5)

    with pytest.raises(ValidationError):
        ModelParameters(max_output_tokens=99999)


def test_token_usage_auto_computes_total() -> None:
    usage = TokenUsage(input_tokens=120, output_tokens=80)
    assert usage.total_tokens == 200


def test_chat_message_and_llm_result_defaults() -> None:
    msg = ChatMessage(role="user", content="Hello")
    assert msg.id
    assert msg.timestamp
    assert msg.estimated_cost_usd == 0.0

    ok_res = LLMResult(text="Hi", model=config.DEFAULT_MODEL_ID)
    assert ok_res.is_success is True

    err_res = LLMResult(error_message="Quota exceeded", error_code=429)
    assert err_res.is_success is False


def test_load_environment_hydrates_empty_or_placeholder_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=dummy-key-from-dotenv\n", encoding="utf-8")

    # Empty OS env var should be hydrated from .env
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert config.load_environment(override=False, env_path=env_file) is True
    assert config.get_api_key() == "dummy-key-from-dotenv"

    # Placeholder OS env var should also be hydrated from .env
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    assert config.load_environment(override=False, env_path=env_file) is True
    assert config.get_api_key() == "dummy-key-from-dotenv"

    # Valid non-empty OS env var is preserved when override=False
    monkeypatch.setenv("GEMINI_API_KEY", "explicit-os-key")
    config.load_environment(override=False, env_path=env_file)
    assert config.get_api_key() == "explicit-os-key"
