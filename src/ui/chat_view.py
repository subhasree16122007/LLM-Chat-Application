"""Chat header, metrics bar, message rendering, and structured response cards."""

from __future__ import annotations

import html
from typing import Any
import streamlit as st

from src.config import SUPPORTED_MODELS
from src.cost_tracker import SessionCostSummary, format_cost_usd
from src.models import ChatMessage

STARTER_PROMPTS: list[str] = [
    "Explain Retrieval-Augmented Generation (RAG) with a simple architecture diagram in text.",
    "Compare temperature vs. top-p when tuning LLM responses.",
    "Write a clean Python async function with retry logic and type hints.",
]


def render_header_and_metrics(
    summary: SessionCostSummary,
    active_model_id: str,
    is_configured: bool,
    env_message: str,
) -> None:
    """Render the top application header, API status pill, and session cost metrics."""
    model_name = SUPPORTED_MODELS[active_model_id].display_name
    status_class = "ok" if is_configured else "warn"
    status_text = "Gemini Ready" if is_configured else "API Key Required"

    st.markdown(
        f"""
        <div class="app-header">
            <div class="app-title-group">
                <h1>✨ Gemini AI Chat</h1>
                <p class="app-subtitle">Module 03 • Multi-turn chat, structured outputs &amp; cost awareness</p>
            </div>
            <div class="status-pill {status_class}">
                <span>{html.escape(status_text)}</span>
                <span>•</span>
                <span>{html.escape(model_name)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not is_configured:
        st.warning(
            f"{env_message} Paste your key into `GEMINI_API_KEY` inside `.env` and click **Test Gemini Connection** or refresh.",
            icon="🔑",
        )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Session Cost", format_cost_usd(summary.total_cost_usd))
    col2.metric("Total Tokens", f"{summary.total_tokens:,}")
    col3.metric("Assistant Turns", str(summary.assistant_turns))
    col4.metric("Budget Used", f"{summary.budget_utilization_pct:.1f}%")

    if summary.is_over_budget:
        st.warning(
            f"Session cost ({format_cost_usd(summary.total_cost_usd)}) reached your configured "
            f"budget threshold ({format_cost_usd(summary.budget_usd)}).",
            icon="💸",
        )


def render_empty_state() -> str | None:
    """Render an onboarding card with clickable starter prompts when chat is empty."""
    st.markdown(
        """
        <div class="empty-hero">
            <h3>Start a conversation with Gemini</h3>
            <p>Ask a question below, switch to <b>Structured JSON Response</b> in the sidebar, or try a starter prompt.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(len(STARTER_PROMPTS))
    for idx, prompt in enumerate(STARTER_PROMPTS):
        with cols[idx]:
            if st.button(prompt, key=f"starter_{idx}", width="stretch"):
                return prompt
    return None


def render_structured_card(data: dict[str, Any], message_id: str) -> str | None:
    """Render a StructuredResponse payload cleanly and return any clicked follow-up."""
    clicked_followup: str | None = None
    category = html.escape(str(data.get("category", "general")))
    confidence = str(data.get("confidence", "medium")).lower()
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"

    st.markdown(
        f"""
        <div class="badge-row">
            <span class="meta-badge">{category}</span>
            <span class="meta-badge confidence-{confidence}">confidence: {confidence}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = data.get("summary")
    if summary:
        st.info(summary, icon="📌")

    detailed = data.get("detailed_answer")
    if detailed:
        st.markdown(detailed)

    key_points = data.get("key_points") or []
    if key_points:
        st.markdown("**Key Takeaways**")
        st.markdown("\n".join(f"- {point}" for point in key_points))

    follow_ups = data.get("follow_up_questions") or []
    if follow_ups:
        st.markdown("**Suggested Follow-ups**")
        cols = st.columns(len(follow_ups))
        for idx, question in enumerate(follow_ups):
            with cols[idx]:
                if st.button(
                    question,
                    key=f"followup_{message_id}_{idx}",
                    width="stretch",
                ):
                    clicked_followup = question

    with st.expander("View Raw JSON"):
        st.json(data)

    return clicked_followup


def render_message_history(messages: list[ChatMessage]) -> str | None:
    """Render all visible user and assistant messages and return any clicked follow-up."""
    clicked_followup: str | None = None

    for msg in messages:
        avatar = "🧑‍💻" if msg.role == "user" else "✨"
        with st.chat_message(msg.role, avatar=avatar):
            if msg.is_error:
                st.error(msg.content, icon="⚠️")
            elif msg.structured_data:
                selected = render_structured_card(msg.structured_data, msg.id)
                if selected:
                    clicked_followup = selected
            else:
                st.markdown(msg.content)

            if msg.role == "assistant" and not msg.is_error:
                model_label = (
                    SUPPORTED_MODELS[msg.model].display_name
                    if msg.model and msg.model in SUPPORTED_MODELS
                    else (msg.model or "Gemini")
                )
                latency_part = f" · {msg.latency_ms} ms" if msg.latency_ms is not None else ""
                st.markdown(
                    f"<div class='msg-meta-footer'>"
                    f"{html.escape(model_label)} · "
                    f"{msg.input_tokens:,} in / {msg.output_tokens:,} out tokens · "
                    f"{format_cost_usd(msg.estimated_cost_usd)}{latency_part}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    return clicked_followup
