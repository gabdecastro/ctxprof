"""Unit tests for multi-provider payload and trace parsers."""

from __future__ import annotations

import json

import pytest

from ctxprof.models import Provider, SegmentCategory
from ctxprof.parsers import detect_provider, parse_trace_text


def test_parse_openai_chat_completions_with_tools_and_media() -> None:
    payload = {
        "model": "gpt-4o",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch current weather.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "Be concise."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Check São Paulo and this radar chart."},
                    {"type": "image_url", "image_url": {"url": "https://example.com/radar.png"}},
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": "Need weather tool.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"São Paulo"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 24}'},
        ],
    }
    records = parse_trace_text(json.dumps(payload))
    assert len(records) == 1
    rec = records[0]
    assert rec.provider == Provider.OPENAI
    assert rec.defined_tools == ["get_weather"]
    assert rec.invoked_tools == ["get_weather"]

    categories = {s.category for s in rec.segments}
    assert SegmentCategory.SYSTEM_PROMPT in categories
    assert SegmentCategory.TOOL_SCHEMA in categories
    assert SegmentCategory.USER_MESSAGE in categories
    assert SegmentCategory.MEDIA_ATTACHMENT in categories
    assert SegmentCategory.REASONING in categories
    assert SegmentCategory.TOOL_CALL in categories
    assert SegmentCategory.TOOL_OUTPUT in categories


def test_parse_openai_responses_api() -> None:
    payload = {
        "model": "o3",
        "instructions": "Solve accurately.",
        "input": [
            {"role": "user", "content": "Run query"},
            {
                "type": "function_call",
                "call_id": "fc_9",
                "name": "sql_query",
                "arguments": '{"q":"SELECT 1"}',
            },
            {"type": "function_call_output", "call_id": "fc_9", "output": "1"},
        ],
    }
    rec = parse_trace_text(json.dumps(payload))[0]
    assert rec.provider == Provider.OPENAI
    assert "sql_query" in rec.invoked_tools
    tool_outs = [s for s in rec.segments if s.category == SegmentCategory.TOOL_OUTPUT]
    assert len(tool_outs) == 1
    assert tool_outs[0].tool_name == "sql_query"


def test_parse_anthropic_messages_with_thinking_and_cache() -> None:
    payload = {
        "model": "claude-sonnet-4-20250514",
        "system": [{"type": "text", "text": "You are a helpful coding assistant."}],
        "tools": [
            {
                "name": "bash",
                "description": "Execute shell command",
                "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            }
        ],
        "messages": [
            {"role": "user", "content": "List files"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Run ls."},
                    {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"cmd": "ls"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "README.md\nsrc/"}
                ],
            },
        ],
        "response": {
            "content": [{"type": "text", "text": "Found README.md and src/."}],
            "usage": {"input_tokens": 120, "cache_read_input_tokens": 80, "output_tokens": 15},
        },
    }
    rec = parse_trace_text(json.dumps(payload))[0]
    assert rec.provider == Provider.ANTHROPIC
    assert rec.reported_input_tokens == 200
    assert rec.reported_cached_tokens == 80
    assert rec.reported_output_tokens == 15
    assert rec.invoked_tools == ["bash"]


def test_parse_gemini_generate_content() -> None:
    payload = {
        "model": "models/gemini-2.5-pro",
        "systemInstruction": {"parts": [{"text": "Always cite docs."}]},
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "search_docs",
                        "description": "Search API docs.",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                    }
                ]
            }
        ],
        "contents": [
            {"role": "user", "parts": [{"text": "How to stream?"}]},
            {
                "role": "model",
                "parts": [
                    {"thought": True, "text": "Let me search docs for streaming."},
                    {"functionCall": {"name": "search_docs", "args": {"q": "stream"}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "search_docs",
                            "response": {"snippet": "Use generate_content_stream."},
                        }
                    }
                ],
            },
        ],
    }
    rec = parse_trace_text(json.dumps(payload))[0]
    assert rec.provider == Provider.GEMINI
    assert rec.defined_tools == ["search_docs"]
    assert rec.invoked_tools == ["search_docs"]
    assert any(s.category == SegmentCategory.REASONING for s in rec.segments)


def test_detect_and_parse_mcp_tools_list() -> None:
    mcp_rpc = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "tools": [
                {
                    "name": "query_db",
                    "description": "Query Postgres.",
                    "inputSchema": {"type": "object", "properties": {"sql": {"type": "string"}}},
                }
            ]
        },
    }
    assert detect_provider(mcp_rpc) == Provider.MCP
    rec = parse_trace_text(json.dumps(mcp_rpc))[0]
    assert rec.provider == Provider.MCP
    assert rec.defined_tools == ["query_db"]
    assert rec.segments[0].metadata["parameter_count"] == 1


def test_empty_input_raises_value_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_trace_text("   \n  ")
