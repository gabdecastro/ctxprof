"""Model context window limits and token pricing registry."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """Context window and per-million-token pricing for an LLM."""

    name: str
    context_window: int
    input_per_1m_usd: float
    output_per_1m_usd: float
    cached_input_per_1m_usd: float
    encoding: str = "o200k_base"


DEFAULT_MODEL_SPEC = ModelSpec(
    name="default",
    context_window=128_000,
    input_per_1m_usd=2.50,
    output_per_1m_usd=10.00,
    cached_input_per_1m_usd=0.625,
    encoding="o200k_base",
)

# Ordered from most-specific prefix to broadest family prefix.
MODEL_REGISTRY: list[tuple[str, ModelSpec]] = [
    # OpenAI
    (
        "gpt-4.1-nano",
        ModelSpec("gpt-4.1-nano", 1_047_576, 0.10, 0.40, 0.025, "o200k_base"),
    ),
    (
        "gpt-4.1-mini",
        ModelSpec("gpt-4.1-mini", 1_047_576, 0.40, 1.60, 0.10, "o200k_base"),
    ),
    (
        "gpt-4.1",
        ModelSpec("gpt-4.1", 1_047_576, 2.00, 8.00, 0.50, "o200k_base"),
    ),
    (
        "gpt-4o-mini",
        ModelSpec("gpt-4o-mini", 128_000, 0.15, 0.60, 0.075, "o200k_base"),
    ),
    (
        "gpt-4o",
        ModelSpec("gpt-4o", 128_000, 2.50, 10.00, 1.25, "o200k_base"),
    ),
    (
        "o4-mini",
        ModelSpec("o4-mini", 200_000, 1.10, 4.40, 0.275, "o200k_base"),
    ),
    (
        "o3-mini",
        ModelSpec("o3-mini", 200_000, 1.10, 4.40, 0.55, "o200k_base"),
    ),
    (
        "o3",
        ModelSpec("o3", 200_000, 2.00, 8.00, 0.50, "o200k_base"),
    ),
    # Anthropic Claude
    (
        "claude-opus-4",
        ModelSpec("claude-opus-4", 200_000, 15.00, 75.00, 1.50, "cl100k_base"),
    ),
    (
        "claude-sonnet-4",
        ModelSpec("claude-sonnet-4", 200_000, 3.00, 15.00, 0.30, "cl100k_base"),
    ),
    (
        "claude-3-7-sonnet",
        ModelSpec("claude-3-7-sonnet", 200_000, 3.00, 15.00, 0.30, "cl100k_base"),
    ),
    (
        "claude-3-5-sonnet",
        ModelSpec("claude-3-5-sonnet", 200_000, 3.00, 15.00, 0.30, "cl100k_base"),
    ),
    (
        "claude-3-5-haiku",
        ModelSpec("claude-3-5-haiku", 200_000, 0.80, 4.00, 0.08, "cl100k_base"),
    ),
    # Google Gemini
    (
        "gemini-2.5-pro",
        ModelSpec("gemini-2.5-pro", 1_048_576, 1.25, 10.00, 0.31, "o200k_base"),
    ),
    (
        "gemini-2.5-flash",
        ModelSpec("gemini-2.5-flash", 1_048_576, 0.30, 2.50, 0.075, "o200k_base"),
    ),
    (
        "gemini-2.0-flash",
        ModelSpec("gemini-2.0-flash", 1_048_576, 0.10, 0.40, 0.025, "o200k_base"),
    ),
]


def resolve_model_spec(model: str | None) -> ModelSpec:
    """Resolve context limit and pricing spec from a model identifier."""
    if not model:
        return DEFAULT_MODEL_SPEC
    normalized = model.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized.removeprefix("models/")
    for prefix, spec in MODEL_REGISTRY:
        if normalized.startswith(prefix) or prefix in normalized:
            return spec
    return DEFAULT_MODEL_SPEC


def estimate_cost_usd(
    model: str | None,
    input_tokens: int,
    output_tokens: int = 0,
    cached_tokens: int = 0,
) -> float:
    """Estimate USD cost for a request/turn accounting for cached prefix tokens."""
    spec = resolve_model_spec(model)
    uncached_input = max(0, input_tokens - max(0, cached_tokens))
    billable_cached = min(max(0, input_tokens), max(0, cached_tokens))
    cost = (
        (uncached_input / 1_000_000) * spec.input_per_1m_usd
        + (billable_cached / 1_000_000) * spec.cached_input_per_1m_usd
        + (max(0, output_tokens) / 1_000_000) * spec.output_per_1m_usd
    )
    return round(cost, 6)


def estimate_input_savings_usd(model: str | None, saved_input_tokens: int) -> float:
    """Estimate USD savings from trimming uncached input tokens."""
    spec = resolve_model_spec(model)
    return round((max(0, saved_input_tokens) / 1_000_000) * spec.input_per_1m_usd, 6)
