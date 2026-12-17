"""Application configuration, environment loading, and model catalog."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import dotenv_values, load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

_PLACEHOLDER_KEYS = {
    "your_gemini_api_key_here",
    "your_api_key_here",
    "your_api_key",
}


def _is_missing_or_placeholder(value: str | None) -> bool:
    """Return True if a key value is empty or matches a known template placeholder."""
    cleaned = (value or "").strip()
    return not cleaned or cleaned.lower() in _PLACEHOLDER_KEYS


def load_environment(override: bool = False, env_path: Path | None = None) -> bool:
    """Load environment variables from the project .env file if present.

    If ``GEMINI_API_KEY`` is already present in ``os.environ`` as an empty string
    or placeholder (for example after an earlier run before ``.env`` was filled),
    this still hydrates the non-empty value from ``.env`` so reruns recover cleanly.
    """
    target_path = env_path or ENV_PATH
    loaded = load_dotenv(dotenv_path=target_path, override=override)

    if target_path.exists() and not override:
        values = dotenv_values(target_path)
        env_key = values.get("GEMINI_API_KEY")
        if _is_missing_or_placeholder(os.getenv("GEMINI_API_KEY")) and not _is_missing_or_placeholder(env_key):
            os.environ["GEMINI_API_KEY"] = (env_key or "").strip()
            loaded = True

        for var_name in ("GEMINI_DEFAULT_MODEL", "SESSION_BUDGET_USD"):
            file_val = (values.get(var_name) or "").strip()
            if not os.getenv(var_name, "").strip() and file_val:
                os.environ[var_name] = file_val
                loaded = True

    return loaded


# Load variables from .env without overriding already-set OS environment variables.
load_environment(override=False)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and reference pricing for a supported Gemini model."""

    model_id: str
    display_name: str
    description: str
    input_price_per_1m: float
    output_price_per_1m: float
    max_output_tokens_limit: int = 8192
    default_max_output_tokens: int = 2048


# Reference USD pricing per 1M tokens for session cost awareness.
SUPPORTED_MODELS: dict[str, ModelSpec] = {
    "gemini-3.7-flash": ModelSpec(
        model_id="gemini-3.7-flash",
        display_name="Gemini 3.7 Flash",
        description="Fast, balanced model for general chat and structured outputs.",
        input_price_per_1m=0.15,
        output_price_per_1m=0.60,
        max_output_tokens_limit=8192,
        default_max_output_tokens=2048,
    ),
    "gemini-3.5-flash-lite": ModelSpec(
        model_id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        description="Ultra-fast, lowest-cost model for high-throughput chat.",
        input_price_per_1m=0.075,
        output_price_per_1m=0.30,
        max_output_tokens_limit=8192,
        default_max_output_tokens=2048,
    ),
    "gemini-3.1-pro-preview": ModelSpec(
        model_id="gemini-3.1-pro-preview",
        display_name="Gemini 3.1 Pro (Preview)",
        description="High-capability reasoning, coding, and deep technical analysis.",
        input_price_per_1m=1.25,
        output_price_per_1m=5.00,
        max_output_tokens_limit=8192,
        default_max_output_tokens=2048,
    ),
    "gemini-2.5-flash": ModelSpec(
        model_id="gemini-2.5-flash",
        display_name="Gemini 2.5 Flash",
        description="Reliable multimodal workhorse with strong speed/quality ratio.",
        input_price_per_1m=0.15,
        output_price_per_1m=0.60,
        max_output_tokens_limit=8192,
        default_max_output_tokens=2048,
    ),
    "gemini-2.5-pro": ModelSpec(
        model_id="gemini-2.5-pro",
        display_name="Gemini 2.5 Pro",
        description="Advanced reasoning model for complex multi-step tasks.",
        input_price_per_1m=1.25,
        output_price_per_1m=10.00,
        max_output_tokens_limit=8192,
        default_max_output_tokens=2048,
    ),
}

DEFAULT_MODEL_ID = "gemini-3.7-flash"

SYSTEM_PROMPT_PRESETS: dict[str, str] = {
    "General Assistant": (
        "You are a helpful, accurate, and concise AI assistant. "
        "Explain concepts clearly, acknowledge uncertainty when appropriate, "
        "and format responses with clean Markdown."
    ),
    "Code & Architecture Tutor": (
        "You are a senior software engineer and mentor. Provide clean, well-structured "
        "code examples, explain trade-offs concisely, and highlight potential edge cases."
    ),
    "Technical Summarizer": (
        "You are a technical analyst. Distill complex topics into clear executive "
        "summaries, structured bullet points, and actionable takeaways."
    ),
    "Concise Analyst": (
        "Answer in as few words as possible without losing accuracy. "
        "Prefer bullet points and direct conclusions."
    ),
}

DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_OUTPUT_TOKENS = 2048
DEFAULT_MAX_HISTORY_TURNS = 12
DEFAULT_SESSION_BUDGET_USD = 1.00


def get_api_key() -> str:
    """Return the configured Gemini API key from environment variables."""
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_default_model() -> str:
    """Return the default model ID, falling back if the env value is unsupported."""
    configured = os.getenv("GEMINI_DEFAULT_MODEL", DEFAULT_MODEL_ID).strip()
    return configured if configured in SUPPORTED_MODELS else DEFAULT_MODEL_ID


def get_session_budget() -> float:
    """Return the configured session budget warning threshold in USD."""
    raw = os.getenv("SESSION_BUDGET_USD", str(DEFAULT_SESSION_BUDGET_USD)).strip()
    try:
        value = float(raw)
        if math.isfinite(value) and value > 0:
            return value
        return DEFAULT_SESSION_BUDGET_USD
    except ValueError:
        return DEFAULT_SESSION_BUDGET_USD


def validate_environment() -> tuple[bool, str]:
    """Check whether required API credentials are present and non-placeholder."""
    api_key = get_api_key()
    if _is_missing_or_placeholder(api_key):
        return (
            False,
            "GEMINI_API_KEY is missing. Add your API key to the `.env` file and restart or reload.",
        )
    return True, "Environment configured."
