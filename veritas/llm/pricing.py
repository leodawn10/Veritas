"""Per-model token pricing, USD per million tokens.

Source: Anthropic first-party API rates (cached 2026-06-24). Partner platforms
(Bedrock, Vertex) bill separately and are not modelled here.

Cache multipliers follow the documented prompt-caching economics: a 5-minute
cache write costs 1.25x base input, a read costs 0.1x.
"""

from dataclasses import dataclass

CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.1


@dataclass(frozen=True)
class ModelPricing:
    input_per_mtok: float
    output_per_mtok: float


PRICING: dict[str, ModelPricing] = {
    "claude-fable-5": ModelPricing(10.00, 50.00),
    "claude-mythos-5": ModelPricing(10.00, 50.00),
    "claude-opus-5": ModelPricing(5.00, 25.00),
    "claude-opus-4-8": ModelPricing(5.00, 25.00),
    "claude-opus-4-7": ModelPricing(5.00, 25.00),
    "claude-opus-4-6": ModelPricing(5.00, 25.00),
    "claude-sonnet-5": ModelPricing(3.00, 15.00),
    "claude-sonnet-4-6": ModelPricing(3.00, 15.00),
    "claude-haiku-4-5": ModelPricing(1.00, 5.00),
}


def cost_usd(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_creation_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float | None:
    """Cost of one call, or None when the model is not in the pricing table.

    Returning None rather than 0.0 keeps an unpriced model visible in the trace
    instead of quietly reporting a free run.
    """
    price = PRICING.get(model)
    if price is None:
        return None
    per_input_token = price.input_per_mtok / 1_000_000
    per_output_token = price.output_per_mtok / 1_000_000
    return (
        input_tokens * per_input_token
        + output_tokens * per_output_token
        + cache_creation_tokens * per_input_token * CACHE_WRITE_MULTIPLIER
        + cache_read_tokens * per_input_token * CACHE_READ_MULTIPLIER
    )


__all__ = ["CACHE_READ_MULTIPLIER", "CACHE_WRITE_MULTIPLIER", "PRICING", "ModelPricing", "cost_usd"]
