"""Conversation history management, context trimming, and Gemini Content conversion."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4
from google.genai import types
from pydantic import BaseModel, Field

from src.config import SYSTEM_PROMPT_PRESETS
from src.models import ChatMessage, MessageRole


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def derive_conversation_title(prompt: str, max_chars: int = 40) -> str:
    """Create a concise sidebar title from the first user prompt."""
    collapsed = " ".join(prompt.strip().split())
    if not collapsed:
        return "New Chat"
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = collapsed[: max_chars - 1].rstrip()
    if " " in cutoff:
        cutoff = cutoff.rsplit(" ", 1)[0]
    return cutoff + "…"


class ExportedConversation(BaseModel):
    """Serializable conversation snapshot for JSON export/import."""

    system_prompt: str
    messages: list[ChatMessage] = Field(default_factory=list)


class HistoryManager:
    """Manages system, user, and assistant messages plus context-window trimming."""

    def __init__(
        self,
        system_prompt: str | None = None,
        messages: list[ChatMessage] | None = None,
    ) -> None:
        default_prompt = SYSTEM_PROMPT_PRESETS["General Assistant"]
        self.system_prompt: str = (
            system_prompt.strip() if system_prompt is not None else default_prompt
        )
        self.messages: list[ChatMessage] = list(messages) if messages else []

    def set_system_prompt(self, prompt: str) -> None:
        """Update the active system instruction."""
        self.system_prompt = prompt.strip()

    def add_message(
        self,
        role: MessageRole,
        content: str,
        *,
        model: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        structured_data: dict[str, Any] | None = None,
        latency_ms: int | None = None,
        is_error: bool = False,
    ) -> ChatMessage:
        """Append a validated ChatMessage to the conversation history."""
        if role == "system":
            self.set_system_prompt(content)

        message = ChatMessage(
            role=role,
            content=content,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost_usd,
            structured_data=structured_data,
            latency_ms=latency_ms,
            is_error=is_error,
        )
        self.messages.append(message)
        return message

    def clear(self, reset_system_prompt: bool = False) -> None:
        """Clear all conversation turns, optionally resetting the system prompt."""
        self.messages.clear()
        if reset_system_prompt:
            self.system_prompt = SYSTEM_PROMPT_PRESETS["General Assistant"]

    def get_display_messages(self, include_system: bool = False) -> list[ChatMessage]:
        """Return messages formatted for UI rendering."""
        if include_system:
            return list(self.messages)
        return [msg for msg in self.messages if msg.role != "system"]

    def get_trimmed_messages(self, max_turns: int = 12) -> list[ChatMessage]:
        """Return recent non-error user/assistant messages bounded by max_turns.

        Each turn corresponds to up to two messages (user + assistant). Trimming
        ensures the returned sequence starts on a 'user' message when possible so
        the Gemini API receives a valid alternating turn sequence.
        """
        if max_turns < 1:
            return []

        conversational = [
            msg
            for msg in self.messages
            if msg.role in ("user", "assistant") and not msg.is_error
        ]
        max_messages = max_turns * 2
        window = conversational[-max_messages:]

        # Drop leading assistant message so context begins with a user prompt.
        while window and window[0].role != "user":
            window.pop(0)

        return window

    def build_gemini_contents(self, max_turns: int = 12) -> list[types.Content]:
        """Convert trimmed conversation history into google-genai Content objects."""
        trimmed = self.get_trimmed_messages(max_turns=max_turns)
        contents: list[types.Content] = []
        for msg in trimmed:
            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )
        return contents

    def export_json(self) -> str:
        """Serialize the current system prompt and messages as formatted JSON."""
        snapshot = ExportedConversation(
            system_prompt=self.system_prompt,
            messages=self.messages,
        )
        return snapshot.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, raw_json: str) -> HistoryManager:
        """Restore a HistoryManager instance from an exported JSON string."""
        try:
            payload = json.loads(raw_json)
            snapshot = ExportedConversation.model_validate(payload)
        except Exception as exc:
            raise ValueError(f"Invalid conversation JSON: {exc}") from exc
        return cls(system_prompt=snapshot.system_prompt, messages=snapshot.messages)


class ConversationRecord(BaseModel):
    """Represents a saved conversation thread shown in the sidebar."""

    id: str = Field(default_factory=lambda: uuid4().hex[:10])
    title: str = "New Chat"
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)
    system_prompt: str = Field(
        default_factory=lambda: SYSTEM_PROMPT_PRESETS["General Assistant"]
    )
    messages: list[ChatMessage] = Field(default_factory=list)


class _SerializedStore(BaseModel):
    """On-disk JSON envelope for ConversationStore."""

    active_id: str | None = None
    conversations: list[ConversationRecord] = Field(default_factory=list)


class ConversationStore:
    """Manages multiple conversation threads with optional JSON disk persistence."""

    def __init__(self, storage_path: Path | None = None) -> None:
        self.storage_path = storage_path
        self.conversations: dict[str, ConversationRecord] = {}
        self.active_id: str = ""
        self._load_or_init()

    def _load_or_init(self) -> None:
        """Load persisted conversations if available, otherwise create one fresh chat."""
        if self.storage_path is not None and self.storage_path.exists():
            try:
                raw = self.storage_path.read_text(encoding="utf-8")
                envelope = _SerializedStore.model_validate_json(raw)
                for record in envelope.conversations:
                    self.conversations[record.id] = record
                if envelope.active_id and envelope.active_id in self.conversations:
                    self.active_id = envelope.active_id
                elif self.conversations:
                    self.active_id = next(iter(self.conversations))
            except Exception:
                self.conversations.clear()

        if not self.conversations:
            initial = ConversationRecord()
            self.conversations[initial.id] = initial
            self.active_id = initial.id

    def save(self) -> None:
        """Persist all conversations to disk when storage_path is configured."""
        if self.storage_path is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        envelope = _SerializedStore(
            active_id=self.active_id,
            conversations=self.list_conversations(),
        )
        self.storage_path.write_text(envelope.model_dump_json(indent=2), encoding="utf-8")

    def list_conversations(self) -> list[ConversationRecord]:
        """Return conversations sorted newest-updated first."""
        return sorted(
            self.conversations.values(),
            key=lambda c: c.updated_at,
            reverse=True,
        )

    def get_active(self) -> ConversationRecord:
        """Return the active ConversationRecord, creating one if missing."""
        if self.active_id not in self.conversations:
            return self.create_conversation()
        return self.conversations[self.active_id]

    def create_conversation(self, system_prompt: str | None = None) -> ConversationRecord:
        """Create a new chat thread, make it active, and persist."""
        prompt = (
            system_prompt.strip()
            if system_prompt is not None and system_prompt.strip()
            else SYSTEM_PROMPT_PRESETS["General Assistant"]
        )
        record = ConversationRecord(system_prompt=prompt)
        self.conversations[record.id] = record
        self.active_id = record.id
        self.save()
        return record

    def set_active(self, conversation_id: str) -> ConversationRecord:
        """Switch the active conversation to conversation_id."""
        if conversation_id not in self.conversations:
            raise KeyError(f"Conversation '{conversation_id}' not found.")
        self.active_id = conversation_id
        self.save()
        return self.conversations[conversation_id]

    def delete_conversation(self, conversation_id: str) -> ConversationRecord:
        """Delete a conversation; guarantees at least one active conversation remains."""
        self.conversations.pop(conversation_id, None)
        if not self.conversations:
            return self.create_conversation()
        if self.active_id not in self.conversations:
            self.active_id = self.list_conversations()[0].id
        self.save()
        return self.conversations[self.active_id]

    def to_history_manager(self, conversation_id: str | None = None) -> HistoryManager:
        """Create a HistoryManager bound to the specified or active conversation."""
        target = (
            self.conversations[conversation_id]
            if conversation_id and conversation_id in self.conversations
            else self.get_active()
        )
        return HistoryManager(
            system_prompt=target.system_prompt,
            messages=target.messages,
        )

    def sync_from_history_manager(
        self,
        manager: HistoryManager,
        conversation_id: str | None = None,
    ) -> ConversationRecord:
        """Update a stored conversation from a HistoryManager and auto-title if needed."""
        target = (
            self.conversations[conversation_id]
            if conversation_id and conversation_id in self.conversations
            else self.get_active()
        )
        target.system_prompt = manager.system_prompt
        target.messages = list(manager.messages)
        target.updated_at = _utc_now_iso()

        if target.title == "New Chat":
            first_user = next((m for m in target.messages if m.role == "user"), None)
            if first_user is not None:
                target.title = derive_conversation_title(first_user.content)

        self.save()
        return target
