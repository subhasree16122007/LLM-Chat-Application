"""Streamlit AppTest smoke tests for the Gemini AI Chat UI."""

from __future__ import annotations

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

from src.history_manager import ConversationStore
from src.llm_client import GeminiClient, StreamEvent
from src.models import LLMResult, TokenUsage

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


class _StubClient(GeminiClient):
    """Stub GeminiClient for offline Streamlit UI end-to-end testing."""

    def is_configured(self) -> tuple[bool, str]:
        return True, "Stub configured."

    def stream_reply(self, contents, params, system_prompt=None):
        result = LLMResult(
            text="Mocked streaming answer.",
            usage=TokenUsage(input_tokens=15, output_tokens=10),
            model=params.model,
            latency_ms=120,
        )
        yield StreamEvent(delta_text="Mocked streaming ", final_result=None)
        yield StreamEvent(delta_text="answer.", final_result=result)

    def generate_reply(self, contents, params, system_prompt=None):
        return LLMResult(
            text="Structured summary.",
            structured_data={
                "summary": "Structured summary.",
                "detailed_answer": "Detailed mocked markdown response.",
                "key_points": ["Point A", "Point B"],
                "category": "coding",
                "confidence": "high",
                "follow_up_questions": ["Follow up?"],
            },
            usage=TokenUsage(input_tokens=20, output_tokens=30),
            model=params.model,
            latency_ms=150,
        )


def test_app_initial_render_and_new_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("src.llm_client.load_environment", lambda override=False: False)

    at = AppTest.from_file(str(APP_PATH))
    at.session_state["conversation_store"] = ConversationStore(
        storage_path=tmp_path / "conversations.json"
    )
    at.run(timeout=15)

    assert not at.exception
    assert len(at.metric) == 4
    assert len(at.chat_input) == 1

    new_chat_btn = next(b for b in at.sidebar.button if b.key == "new_chat_btn")
    new_chat_btn.click().run(timeout=15)
    assert not at.exception
    assert len(at.session_state["conversation_store"].conversations) == 2


def test_app_handles_missing_api_key_on_chat_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("src.config.ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr("src.llm_client.load_environment", lambda override=False: False)

    at = AppTest.from_file(str(APP_PATH))
    at.session_state["conversation_store"] = ConversationStore(
        storage_path=tmp_path / "conversations.json"
    )
    at.run(timeout=15)

    at.chat_input[0].set_value("Hello Gemini").run(timeout=15)
    assert not at.exception
    assert len(at.error) >= 1
    assert "GEMINI_API_KEY" in at.error[0].value


def test_app_new_chat_preserves_env_api_key_across_reruns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=dummy-test-key-value\n", encoding="utf-8")
    monkeypatch.setattr("src.config.ENV_PATH", env_file)
    # Simulate an empty GEMINI_API_KEY inherited in os.environ before .env reload
    monkeypatch.setenv("GEMINI_API_KEY", "")

    at = AppTest.from_file(str(APP_PATH))
    at.session_state["conversation_store"] = ConversationStore(
        storage_path=tmp_path / "conversations.json"
    )
    at.run(timeout=15)

    assert not at.exception
    assert at.session_state["gemini_client"].is_configured()[0] is True

    # Click "+ New Chat" and verify API key stays configured on the rerun
    new_chat_btn = next(b for b in at.sidebar.button if b.key == "new_chat_btn")
    new_chat_btn.click().run(timeout=15)
    assert not at.exception
    assert len(at.session_state["conversation_store"].conversations) == 2
    assert at.session_state["gemini_client"].is_configured()[0] is True


def test_app_end_to_end_chat_and_structured_mode(tmp_path: Path) -> None:
    at = AppTest.from_file(str(APP_PATH))
    at.session_state["conversation_store"] = ConversationStore(
        storage_path=tmp_path / "conversations.json"
    )
    at.session_state["gemini_client"] = _StubClient()
    at.run(timeout=15)

    # Standard streaming turn
    at.chat_input[0].set_value("Explain Python generators").run(timeout=15)
    assert not at.exception
    active_messages = at.session_state["conversation_store"].get_active().messages
    assert len(active_messages) == 2
    assert active_messages[1].content == "Mocked streaming answer."

    # Enable Structured JSON Response toggle in sidebar and submit another turn
    structured_toggle = next(
        t for t in at.sidebar.toggle if t.label == "Structured JSON Response"
    )
    structured_toggle.set_value(True).run(timeout=15)
    at.chat_input[0].set_value("Give structured overview").run(timeout=15)
    assert not at.exception
    active_messages = at.session_state["conversation_store"].get_active().messages
    assert len(active_messages) == 4
    assert active_messages[3].structured_data is not None
    assert active_messages[3].structured_data["confidence"] == "high"
