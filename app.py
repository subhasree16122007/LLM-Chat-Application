"""Streamlit entry point for the Module 03 Gemini AI Chat Application."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.config import (
    BASE_DIR,
    DEFAULT_MAX_HISTORY_TURNS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    get_default_model,
    get_session_budget,
    load_environment,
)
from src.cost_tracker import summarize_session_costs
from src.history_manager import ConversationStore, HistoryManager
from src.llm_client import GeminiClient, estimate_result_cost
from src.models import LLMResult, ModelParameters
from src.ui.chat_view import (
    render_empty_state,
    render_header_and_metrics,
    render_message_history,
    render_structured_card,
)
from src.ui.sidebar import render_sidebar

STYLES_PATH = BASE_DIR / "assets" / "styles.css"
CONVERSATIONS_PATH = BASE_DIR / "exports" / "conversations.json"


def _load_styles(path: Path) -> None:
    """Inject custom CSS into the Streamlit page if available."""
    if path.exists():
        css = path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    """Initialize persistent session state objects on first load."""
    load_environment(override=False)

    if "conversation_store" not in st.session_state:
        st.session_state.conversation_store = ConversationStore(
            storage_path=CONVERSATIONS_PATH
        )

    if "model_params" not in st.session_state:
        st.session_state.model_params = ModelParameters(
            model=get_default_model(),
            temperature=DEFAULT_TEMPERATURE,
            top_p=DEFAULT_TOP_P,
            max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
            stream=True,
            structured_output=False,
            max_history_turns=DEFAULT_MAX_HISTORY_TURNS,
        )

    if "session_budget_usd" not in st.session_state:
        st.session_state.session_budget_usd = get_session_budget()

    if "gemini_client" not in st.session_state:
        st.session_state.gemini_client = GeminiClient()

    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _handle_user_prompt(
    prompt: str,
    store: ConversationStore,
    history: HistoryManager,
    client: GeminiClient,
    params: ModelParameters,
) -> None:
    """Process a user prompt, invoke Gemini, display response, and persist state."""
    cleaned = prompt.strip()
    if not cleaned:
        return

    active_conv = store.get_active()
    history.add_message("user", cleaned)
    store.sync_from_history_manager(history, active_conv.id)

    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(cleaned)

    contents = history.build_gemini_contents(max_turns=params.max_history_turns)

    with st.chat_message("assistant", avatar="✨"):
        final_result: LLMResult | None = None

        if params.stream and not params.structured_output:
            stream_box = st.empty()
            accumulated = ""
            with st.spinner("Connecting to Gemini..."):
                stream_iter = client.stream_reply(
                    contents=contents,
                    params=params,
                    system_prompt=history.system_prompt,
                )
                first_event = next(stream_iter, None)

            if first_event is not None:
                if first_event.delta_text:
                    accumulated += first_event.delta_text
                    stream_box.markdown(accumulated + "▌")
                if first_event.final_result is not None:
                    final_result = first_event.final_result

                for event in stream_iter:
                    if event.delta_text:
                        accumulated += event.delta_text
                        stream_box.markdown(accumulated + "▌")
                    if event.final_result is not None:
                        final_result = event.final_result

            if final_result is not None and final_result.is_success:
                stream_box.markdown(final_result.text)
            elif final_result is not None:
                stream_box.empty()
                st.error(final_result.error_message or "Failed to generate response.", icon="⚠️")
            else:
                st.error("No response received from Gemini.", icon="⚠️")
        else:
            label = (
                "Generating structured response..."
                if params.structured_output
                else "Thinking..."
            )
            with st.spinner(label):
                final_result = client.generate_reply(
                    contents=contents,
                    params=params,
                    system_prompt=history.system_prompt,
                )

            if final_result.is_success:
                if final_result.structured_data:
                    render_structured_card(final_result.structured_data, "live")
                else:
                    st.markdown(final_result.text)
            else:
                st.error(final_result.error_message or "Failed to generate response.", icon="⚠️")

    if final_result is not None and final_result.is_success:
        cost_usd = estimate_result_cost(final_result)
        history.add_message(
            "assistant",
            final_result.text,
            model=final_result.model,
            input_tokens=final_result.usage.input_tokens,
            output_tokens=final_result.usage.output_tokens,
            estimated_cost_usd=cost_usd,
            structured_data=final_result.structured_data,
            latency_ms=final_result.latency_ms,
        )
    else:
        error_text = (
            final_result.error_message
            if final_result and final_result.error_message
            else "Failed to receive a valid response from Gemini."
        )
        history.add_message(
            "assistant",
            error_text,
            model=params.model,
            latency_ms=final_result.latency_ms if final_result else None,
            is_error=True,
        )

    store.sync_from_history_manager(history, active_conv.id)
    st.rerun()


def main() -> None:
    """Run the Streamlit Gemini AI Chat Application."""
    st.set_page_config(
        page_title="Gemini AI Chat",
        page_icon="✨",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_environment(override=False)
    _load_styles(STYLES_PATH)
    _init_session_state()

    store: ConversationStore = st.session_state.conversation_store
    client: GeminiClient = st.session_state.gemini_client
    active_conv = store.get_active()
    history = store.to_history_manager(active_conv.id)

    sidebar_state = render_sidebar(
        store=store,
        history=history,
        current_params=st.session_state.model_params,
        client=client,
        session_budget_usd=st.session_state.session_budget_usd,
    )

    st.session_state.model_params = sidebar_state.params
    st.session_state.session_budget_usd = sidebar_state.budget_usd

    if sidebar_state.action_taken:
        st.rerun()

    if sidebar_state.system_prompt != history.system_prompt:
        history.set_system_prompt(sidebar_state.system_prompt)
        store.sync_from_history_manager(history, active_conv.id)

    is_configured, env_message = client.is_configured()
    display_messages = history.get_display_messages(include_system=False)
    cost_summary = summarize_session_costs(
        display_messages,
        budget_usd=st.session_state.session_budget_usd,
    )

    render_header_and_metrics(
        summary=cost_summary,
        active_model_id=sidebar_state.params.model,
        is_configured=is_configured,
        env_message=env_message,
    )

    if not display_messages:
        starter_clicked = render_empty_state()
        if starter_clicked:
            st.session_state.pending_prompt = starter_clicked
            st.rerun()
    else:
        followup_clicked = render_message_history(display_messages)
        if followup_clicked:
            st.session_state.pending_prompt = followup_clicked
            st.rerun()

    user_input = st.chat_input("Ask Gemini anything...")
    prompt_to_send = user_input or st.session_state.pending_prompt
    if prompt_to_send:
        st.session_state.pending_prompt = None
        _handle_user_prompt(
            prompt=prompt_to_send,
            store=store,
            history=history,
            client=client,
            params=sidebar_state.params,
        )


if __name__ == "__main__":
    main()
