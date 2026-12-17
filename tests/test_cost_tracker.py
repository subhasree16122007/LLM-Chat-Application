"""Unit tests for token cost calculation and session budget tracking."""

from __future__ import annotations

from src.cost_tracker import (
    calculate_cost_usd,
    format_cost_usd,
    summarize_session_costs,
)
from src.models import ChatMessage


def test_calculate_cost_usd_known_model() -> None:
    # gemini-3.7-flash: $0.15 / 1M input, $0.60 / 1M output
    cost = calculate_cost_usd("gemini-3.7-flash", input_tokens=1_000_000, output_tokens=500_000)
    assert cost == 0.45


def test_calculate_cost_usd_unknown_or_negative() -> None:
    assert calculate_cost_usd("unknown-model", input_tokens=1000, output_tokens=1000) == 0.0
    assert calculate_cost_usd("gemini-3.7-flash", input_tokens=-100, output_tokens=-50) == 0.0


def test_summarize_session_costs_and_budget_threshold() -> None:
    messages = [
        ChatMessage(role="user", content="Hi"),
        ChatMessage(
            role="assistant",
            content="Hello!",
            model="gemini-3.7-flash",
            input_tokens=1000,
            output_tokens=500,
            estimated_cost_usd=0.05,
        ),
        ChatMessage(
            role="assistant",
            content="Error happened",
            is_error=True,
            estimated_cost_usd=0.0,
        ),
        ChatMessage(
            role="assistant",
            content="Second reply",
            model="gemini-3.7-flash",
            input_tokens=2000,
            output_tokens=1000,
            estimated_cost_usd=0.06,
        ),
    ]
    summary = summarize_session_costs(messages, budget_usd=0.10)
    assert summary.total_input_tokens == 3000
    assert summary.total_output_tokens == 1500
    assert summary.total_tokens == 4500
    assert summary.total_cost_usd == 0.11
    assert summary.assistant_turns == 2
    assert summary.is_over_budget is True
    assert summary.budget_utilization_pct == 110.0


def test_format_cost_usd() -> None:
    assert format_cost_usd(0.0) == "$0.0000"
    assert format_cost_usd(0.00045) == "$0.000450"
    assert format_cost_usd(0.12345) == "$0.1235"
