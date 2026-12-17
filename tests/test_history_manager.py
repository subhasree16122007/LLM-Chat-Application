"""Unit tests for conversation history management and Gemini Content conversion."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.history_manager import ConversationStore, HistoryManager, derive_conversation_title


def test_history_adds_roles_and_excludes_system_from_display() -> None:
    manager = HistoryManager(system_prompt="Be concise.")
    manager.add_message("system", "Updated system rule.")
    manager.add_message("user", "Hello")
    manager.add_message("assistant", "Hi there!", input_tokens=10, output_tokens=5)

    assert manager.system_prompt == "Updated system rule."
    display = manager.get_display_messages(include_system=False)
    assert [m.role for m in display] == ["user", "assistant"]


def test_trimmed_messages_excludes_errors_and_starts_on_user() -> None:
    manager = HistoryManager()
    manager.add_message("user", "Turn 1")
    manager.add_message("assistant", "Reply 1")
    manager.add_message("user", "Turn 2")
    manager.add_message("assistant", "API error", is_error=True)
    manager.add_message("assistant", "Reply 2")
    manager.add_message("user", "Turn 3")
    manager.add_message("assistant", "Reply 3")

    trimmed = manager.get_trimmed_messages(max_turns=2)
    assert [m.content for m in trimmed] == ["Turn 2", "Reply 2", "Turn 3", "Reply 3"]
    assert trimmed[0].role == "user"


def test_build_gemini_contents_maps_assistant_to_model() -> None:
    manager = HistoryManager()
    manager.add_message("user", "What is RAG?")
    manager.add_message("assistant", "Retrieval-Augmented Generation.")
    manager.add_message("user", "Give an example.")

    contents = manager.build_gemini_contents(max_turns=5)
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1].parts[0].text == "Retrieval-Augmented Generation."


def test_export_and_import_json_roundtrip() -> None:
    manager = HistoryManager(system_prompt="Tutor mode")
    manager.add_message("user", "Explain embeddings")
    manager.add_message("assistant", "Vectors representing semantic meaning.")

    exported = manager.export_json()
    restored = HistoryManager.from_json(exported)
    assert restored.system_prompt == "Tutor mode"
    assert len(restored.messages) == 2
    assert restored.messages[0].content == "Explain embeddings"


def test_from_json_rejects_invalid_payload() -> None:
    with pytest.raises(ValueError, match="Invalid conversation JSON"):
        HistoryManager.from_json("{not valid json")


def test_conversation_store_lifecycle_and_persistence(tmp_path: Path) -> None:
    store_file = tmp_path / "conversations.json"
    store = ConversationStore(storage_path=store_file)

    first = store.get_active()
    assert first.title == "New Chat"

    manager = store.to_history_manager(first.id)
    manager.add_message("user", "How do Python decorators work in practice?")
    manager.add_message("assistant", "Decorators wrap functions cleanly.")
    store.sync_from_history_manager(manager, first.id)

    assert store.get_active().title == "How do Python decorators work in…"
    assert store_file.exists()

    second = store.create_conversation(system_prompt="Custom prompt")
    assert store.active_id == second.id
    assert len(store.list_conversations()) == 2

    reloaded = ConversationStore(storage_path=store_file)
    assert reloaded.active_id == second.id
    assert len(reloaded.list_conversations()) == 2

    reloaded.delete_conversation(second.id)
    assert reloaded.active_id == first.id
    reloaded.delete_conversation(first.id)
    assert len(reloaded.list_conversations()) == 1
    assert reloaded.get_active().title == "New Chat"


def test_derive_conversation_title_collapses_whitespace() -> None:
    assert derive_conversation_title("   ") == "New Chat"
    assert derive_conversation_title("  Hello   world  ") == "Hello world"
