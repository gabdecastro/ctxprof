"""Normalized domain models for context window profiling and diagnostics."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Provider(StrEnum):
    """Supported LLM and tool ecosystems."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    MCP = "mcp"
    GENERIC = "generic"


class SegmentCategory(StrEnum):
    """Semantic categories composing a model's context window."""

    SYSTEM_PROMPT = "system_prompt"
    TOOL_SCHEMA = "tool_schema"
    USER_MESSAGE = "user_message"
    ASSISTANT_MESSAGE = "assistant_message"
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    TOOL_OUTPUT = "tool_output"
    MEDIA_ATTACHMENT = "media_attachment"


CATEGORY_LABELS: dict[SegmentCategory, str] = {
    SegmentCategory.SYSTEM_PROMPT: "System Prompt",
    SegmentCategory.TOOL_SCHEMA: "Tool Schemas",
    SegmentCategory.USER_MESSAGE: "User Messages",
    SegmentCategory.ASSISTANT_MESSAGE: "Assistant Text",
    SegmentCategory.REASONING: "Reasoning / Thinking",
    SegmentCategory.TOOL_CALL: "Tool Calls",
    SegmentCategory.TOOL_OUTPUT: "Tool Outputs",
    SegmentCategory.MEDIA_ATTACHMENT: "Media / Attachments",
}


class Severity(StrEnum):
    """Diagnostic finding severity level."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class ContextSegment(BaseModel):
    """A discrete slice of tokens inside a single turn's context window."""

    id: str
    category: SegmentCategory
    label: str
    content: str
    tokens: int = 0
    char_count: int = 0
    tool_name: str | None = None
    role: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnRecord(BaseModel):
    """Normalized representation of a single LLM request/response turn or MCP manifest."""

    turn_index: int
    timestamp: str | None = None
    provider: Provider = Provider.GENERIC
    model: str = "gpt-4o"
    segments: list[ContextSegment] = Field(default_factory=list)
    output_segments: list[ContextSegment] = Field(default_factory=list)
    defined_tools: list[str] = Field(default_factory=list)
    invoked_tools: list[str] = Field(default_factory=list)
    reported_input_tokens: int | None = None
    reported_output_tokens: int | None = None
    reported_cached_tokens: int | None = None
    latency_ms: float | None = None


class ToolFootprint(BaseModel):
    """Aggregated token footprint and usage metrics for a single tool definition."""

    name: str
    schema_tokens: int
    turns_present: int
    cumulative_schema_tokens: int
    call_count: int
    output_tokens_total: int = 0
    description_length: int = 0
    parameter_count: int = 0
    unused: bool = False


class DiagnosticFinding(BaseModel):
    """An actionable waste or context degradation issue detected by the analyzer."""

    code: str
    severity: Severity
    title: str
    description: str
    recommendation: str
    estimated_token_savings: int = 0
    estimated_cost_savings_usd: float = 0.0
    affected_turns: list[int] = Field(default_factory=list)
    target: str | None = None


class TurnProfile(BaseModel):
    """Profiled token breakdown and metrics for a single turn."""

    turn_index: int
    timestamp: str | None = None
    provider: Provider
    model: str
    context_window_limit: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    utilization_pct: float
    estimated_cost_usd: float
    delta_input_tokens: int = 0
    latency_ms: float | None = None
    category_tokens: dict[str, int] = Field(default_factory=dict)
    segments: list[ContextSegment] = Field(default_factory=list)
    output_segments: list[ContextSegment] = Field(default_factory=list)
    defined_tools: list[str] = Field(default_factory=list)
    invoked_tools: list[str] = Field(default_factory=list)


class SessionProfile(BaseModel):
    """Complete profiling report across one or more turns."""

    source_name: str
    provider: Provider
    primary_model: str
    context_window_limit: int
    turn_count: int
    peak_input_tokens: int
    peak_utilization_pct: float
    cumulative_input_tokens: int
    cumulative_output_tokens: int
    cumulative_cached_tokens: int = 0
    total_estimated_cost_usd: float
    potential_token_savings: int = 0
    potential_savings_pct: float = 0.0
    potential_cost_savings_usd: float = 0.0
    health_score: int = 100
    category_totals: dict[str, int] = Field(default_factory=dict)
    peak_turn_categories: dict[str, int] = Field(default_factory=dict)
    turns: list[TurnProfile] = Field(default_factory=list)
    tools: list[ToolFootprint] = Field(default_factory=list)
    findings: list[DiagnosticFinding] = Field(default_factory=list)
