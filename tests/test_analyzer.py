"""Unit tests for the context analyzer, deduplication, and waste diagnostics."""

from __future__ import annotations

import json

from ctxprof.analyzer import analyze_text
from ctxprof.pricing import estimate_cost_usd, resolve_model_spec


def test_multi_turn_tool_call_deduplication() -> None:
    """Echoed tool calls in conversation history must not inflate invocation counts."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "unused_heavy_tool",
                "description": "Verbose enterprise cloud schema description " * 120,
                "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
            },
        },
    ]
    call = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
            }
        ],
    }
    out = {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "print(1)"}

    t1 = {"model": "gpt-4o", "tools": tools, "messages": [{"role": "user", "content": "Read a.py"}], "response": {"choices": [{"message": call}]}}
    t2 = {"model": "gpt-4o", "tools": tools, "messages": [{"role": "user", "content": "Read a.py"}, call, out]}
    t3 = {"model": "gpt-4o", "tools": tools, "messages": [{"role": "user", "content": "Read a.py"}, call, out, {"role": "assistant", "content": "Done"}, {"role": "user", "content": "Thanks"}]}

    jsonl = "\n".join(json.dumps(t) for t in (t1, t2, t3))
    profile = analyze_text(jsonl)

    by_name = {tf.name: tf for tf in profile.tools}
    assert by_name["read_file"].call_count == 1
    assert by_name["read_file"].unused is False
    assert by_name["unused_heavy_tool"].call_count == 0
    assert by_name["unused_heavy_tool"].unused is True
    assert by_name["unused_heavy_tool"].turns_present == 3

    codes = {f.code for f in profile.findings}
    assert "UNUSED_TOOL_SCHEMAS" in codes
    assert "VERBOSE_TOOL_SCHEMA" in codes
    assert "UNCACHED_MULTI_TURN_PREFIX" in codes


def test_duplicate_context_and_oversized_output_detection() -> None:
    repeated_chunk = ("Important architectural specification paragraph with many details. " * 30).strip()
    big_output = ("ROW_DATA_COLUMN_VALUE=1234567890 " * 250).strip()
    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": repeated_chunk},
            {"role": "user", "content": repeated_chunk},
            {"role": "tool", "name": "dump_table", "content": big_output},
        ],
    }
    profile = analyze_text(json.dumps(payload))
    codes = {f.code for f in profile.findings}
    assert "DUPLICATE_CONTEXT" in codes
    assert "OVERSIZED_TOOL_OUTPUT" in codes
    assert profile.potential_token_savings > 500
    assert profile.health_score < 85


def test_pricing_with_cached_tokens() -> None:
    spec = resolve_model_spec("models/gemini-2.5-pro")
    assert spec.name == "gemini-2.5-pro"
    assert spec.context_window >= 1_000_000

    uncached_cost = estimate_cost_usd("claude-sonnet-4", input_tokens=100_000, output_tokens=0, cached_tokens=0)
    cached_cost = estimate_cost_usd("claude-sonnet-4", input_tokens=100_000, output_tokens=0, cached_tokens=90_000)
    assert cached_cost < uncached_cost * 0.25
