"""API-equivalent cost from ``config/prices.yaml`` (maintained by the user, not authoritative)."""

from __future__ import annotations

from typing import Any


def api_cost_usd(
    prices: dict[str, Any], model: str, input_tokens: int, output_tokens: int
) -> float:
    """Cost in USD, or NaN when the model is not in the price file (reported as unknown)."""
    entry = prices.get("models", {}).get(model)
    if entry is None:
        return float("nan")
    return (
        input_tokens * float(entry["input_per_mtok"])
        + output_tokens * float(entry["output_per_mtok"])
    ) / 1_000_000
