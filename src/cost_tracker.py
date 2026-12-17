"""Token cost estimation and session budget tracking utilities."""

from __future__ import annotations

from typing import Sequence
from pydantic import BaseModel, Field

from src.config import SUPPORTED_MODELS, get_session_budget
from src.models import ChatMessage


class SessionCostSummary(BaseModel):
    """Aggregated token usage and estimated USD cost for the current chat session."""

    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    assistant_turns: int = Field(default=0, ge=0)
    budget_usd: float = Field(default=1.0, gt=0.0)
    budget_utilization_pct: float = Field(default=0.0, ge=0.0)
    is_over_budget: bool = False


def calculate_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate request cost in USD using the reference pricing table in config."""
    spec = SUPPORTED_MODELS.get(model_id)
    if spec is None:
        return 0.0

    safe_input = max(0, input_tokens)
    safe_output = max(0, output_tokens)
    input_cost = (safe_input / 1_000_000) * spec.input_price_per_1m
    output_cost = (safe_output / 1_000_000) * spec.output_price_per_1m
    return round(input_cost + output_cost, 8)


def summarize_session_costs(
    messages: Sequence[ChatMessage],
    budget_usd: float | None = None,
) -> SessionCostSummary:
    """Compute cumulative tokens, cost, and budget status across conversation messages."""
    effective_budget = (
        budget_usd if budget_usd is not None and budget_usd > 0 else get_session_budget()
    )

    total_input = 0
    total_output = 0
    total_cost = 0.0
    assistant_turns = 0

    for msg in messages:
        total_input += max(0, msg.input_tokens)
        total_output += max(0, msg.output_tokens)
        total_cost += max(0.0, msg.estimated_cost_usd)
        if msg.role == "assistant" and not msg.is_error:
            assistant_turns += 1

    total_tokens = total_input + total_output
    utilization = (total_cost / effective_budget) * 100.0 if effective_budget > 0 else 0.0

    return SessionCostSummary(
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_tokens=total_tokens,
        total_cost_usd=round(total_cost, 8),
        assistant_turns=assistant_turns,
        budget_usd=effective_budget,
        budget_utilization_pct=round(utilization, 2),
        is_over_budget=total_cost >= effective_budget,
    )


def format_cost_usd(amount: float) -> str:
    """Format a USD cost value cleanly for display in metrics and message footers."""
    safe_amount = max(0.0, amount)
    if safe_amount == 0:
        return "$0.0000"
    if safe_amount < 0.01:
        return f"${safe_amount:.6f}"
    return f"${safe_amount:.4f}"
