"""Sidebar controls for conversations, model selection, parameters, and API status."""

from __future__ import annotations

from dataclasses import dataclass
import streamlit as st

from src.config import (
    DEFAULT_SESSION_BUDGET_USD,
    SUPPORTED_MODELS,
    SYSTEM_PROMPT_PRESETS,
)
from src.history_manager import ConversationStore, HistoryManager
from src.llm_client import GeminiClient
from src.models import ModelParameters


@dataclass
class SidebarResult:
    """Updated configuration and navigation actions returned by render_sidebar."""

    params: ModelParameters
    system_prompt: str
    budget_usd: float
    action_taken: bool = False


def render_sidebar(
    store: ConversationStore,
    history: HistoryManager,
    current_params: ModelParameters,
    client: GeminiClient,
    session_budget_usd: float,
) -> SidebarResult:
    """Render the sidebar with chat history navigation and generation settings."""
    action_taken = False
    active_conv = store.get_active()

    with st.sidebar:
        st.markdown("### Conversations")
        if st.button("＋ New Chat", type="primary", width="stretch", key="new_chat_btn"):
            store.create_conversation(system_prompt=history.system_prompt)
            st.session_state.pending_prompt = None
            action_taken = True

        conversations = store.list_conversations()
        with st.container(height=210, border=False):
            for conv in conversations:
                is_active = conv.id == active_conv.id
                msg_count = sum(1 for m in conv.messages if m.role in ("user", "assistant"))
                label = f"{'▸ ' if is_active else ''}{conv.title}"
                col_select, col_delete = st.columns([5, 1], vertical_alignment="center")
                with col_select:
                    if st.button(
                        label,
                        key=f"select_conv_{conv.id}",
                        type="secondary" if not is_active else "primary",
                        help=f"{msg_count} message(s) • Updated {conv.updated_at}",
                        width="stretch",
                    ):
                        if not is_active:
                            store.set_active(conv.id)
                            action_taken = True
                with col_delete:
                    if st.button(
                        "🗑",
                        key=f"delete_conv_{conv.id}",
                        help="Delete conversation",
                        width="stretch",
                    ):
                        store.delete_conversation(conv.id)
                        action_taken = True

        st.divider()
        st.markdown("### Model & Parameters")

        model_ids = list(SUPPORTED_MODELS.keys())
        current_idx = (
            model_ids.index(current_params.model)
            if current_params.model in model_ids
            else 0
        )
        selected_model = st.selectbox(
            "Gemini Model",
            options=model_ids,
            index=current_idx,
            format_func=lambda mid: SUPPORTED_MODELS[mid].display_name,
        )
        spec = SUPPORTED_MODELS[selected_model]
        st.caption(
            f"{spec.description}  \n"
            f"Est. ${spec.input_price_per_1m:.3f}/1M in · ${spec.output_price_per_1m:.2f}/1M out"
        )

        structured_output = st.toggle(
            "Structured JSON Response",
            value=current_params.structured_output,
            help="Enforces a Pydantic schema with summary, key points, confidence, and follow-ups.",
        )

        stream_enabled = st.toggle(
            "Stream Responses",
            value=current_params.stream and not structured_output,
            disabled=structured_output,
            help="Streams tokens live in Standard Chat mode. Disabled automatically for Structured JSON.",
        )

        with st.expander("Generation Settings", expanded=False):
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=float(current_params.temperature),
                step=0.05,
                help="Higher values increase creativity; lower values make outputs more deterministic.",
            )
            top_p = st.slider(
                "Top-p",
                min_value=0.0,
                max_value=1.0,
                value=float(current_params.top_p),
                step=0.05,
            )
            max_output_tokens = st.slider(
                "Max Output Tokens",
                min_value=64,
                max_value=spec.max_output_tokens_limit,
                value=min(current_params.max_output_tokens, spec.max_output_tokens_limit),
                step=64,
            )
            max_history_turns = st.slider(
                "Context Window (Turns)",
                min_value=1,
                max_value=30,
                value=int(current_params.max_history_turns),
                step=1,
                help="Maximum recent user/assistant turns sent to Gemini per request.",
            )
            budget_usd = st.number_input(
                "Session Budget Warning (USD)",
                min_value=0.05,
                max_value=100.0,
                value=float(session_budget_usd or DEFAULT_SESSION_BUDGET_USD),
                step=0.25,
                format="%.2f",
            )

        with st.expander("System Instructions", expanded=False):
            preset_names = list(SYSTEM_PROMPT_PRESETS.keys()) + ["Custom"]
            matching_preset = next(
                (
                    name
                    for name, text in SYSTEM_PROMPT_PRESETS.items()
                    if text == history.system_prompt
                ),
                "Custom",
            )
            chosen_preset = st.selectbox(
                "Persona Preset",
                options=preset_names,
                index=preset_names.index(matching_preset),
                key=f"preset_select_{active_conv.id}",
            )

            prompt_key = f"system_prompt_input_{active_conv.id}"
            if chosen_preset != "Custom":
                preset_text = SYSTEM_PROMPT_PRESETS[chosen_preset]
                if st.session_state.get(f"last_preset_{active_conv.id}") != chosen_preset:
                    st.session_state[prompt_key] = preset_text
                st.session_state[f"last_preset_{active_conv.id}"] = chosen_preset
            else:
                st.session_state[f"last_preset_{active_conv.id}"] = "Custom"

            if prompt_key not in st.session_state:
                st.session_state[prompt_key] = history.system_prompt

            system_prompt = st.text_area(
                "System Prompt",
                key=prompt_key,
                height=115,
                help="Sent via Gemini system_instruction for every turn in this chat.",
            )

        st.divider()
        st.markdown("### API & Actions")

        is_ok, env_msg = client.is_configured()
        if is_ok:
            st.success("API key loaded securely from `.env`", icon="🔒")
        else:
            st.warning(env_msg, icon="⚠️")

        if st.button("Test Gemini Connection", width="stretch", key="test_conn_btn"):
            with st.spinner("Testing Gemini API connection..."):
                probe = client.test_connection(model=selected_model)
            if probe.is_success:
                st.success(
                    f"Connected to {spec.display_name} ({probe.latency_ms} ms)",
                    icon="✅",
                )
            else:
                st.error(probe.error_message or "Connection test failed.", icon="❌")

        col_clear, col_export = st.columns(2)
        with col_clear:
            if st.button("Clear Chat", width="stretch", key="clear_chat_btn"):
                history.clear(reset_system_prompt=False)
                store.sync_from_history_manager(history, active_conv.id)
                action_taken = True
        with col_export:
            st.download_button(
                "Export JSON",
                data=history.export_json(),
                file_name=f"chat_{active_conv.id}.json",
                mime="application/json",
                width="stretch",
                disabled=len(history.messages) == 0,
            )

    updated_params = ModelParameters(
        model=selected_model,
        temperature=temperature,
        top_p=top_p,
        max_output_tokens=max_output_tokens,
        stream=stream_enabled and not structured_output,
        structured_output=structured_output,
        max_history_turns=max_history_turns,
    )

    return SidebarResult(
        params=updated_params,
        system_prompt=system_prompt.strip(),
        budget_usd=float(budget_usd),
        action_taken=action_taken,
    )
