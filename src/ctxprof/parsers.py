"""Multi-provider payload and trace parsers (OpenAI, Anthropic, Gemini, MCP)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ctxprof.models import ContextSegment, Provider, SegmentCategory, TurnRecord
from ctxprof.tokenizer import count_json_tokens, count_tokens, serialize_for_token_count


def _extract_param_count(schema: Any) -> int:
    """Count top-level properties in a JSON Schema parameter object."""
    if not isinstance(schema, dict):
        return 0
    props = schema.get("properties")
    if isinstance(props, dict):
        return len(props)
    return 0


def _make_segment(
    seg_id: str,
    category: SegmentCategory,
    label: str,
    raw_content: Any,
    model: str,
    *,
    tool_name: str | None = None,
    role: str | None = None,
    is_structured: bool = False,
    metadata: dict[str, Any] | None = None,
) -> ContextSegment:
    """Create a ContextSegment and compute its token and character counts."""
    text = serialize_for_token_count(raw_content)
    tokens = (
        count_json_tokens(raw_content, model=model)
        if is_structured
        else count_tokens(text, model=model) + 3
    )
    return ContextSegment(
        id=seg_id,
        category=category,
        label=label,
        content=text,
        tokens=tokens,
        char_count=len(text),
        tool_name=tool_name,
        role=role,
        metadata=metadata or {},
    )


def detect_provider(payload: dict[str, Any], explicit_provider: str | None = None) -> Provider:
    """Detect provider ecosystem from payload keys and model identifier."""
    if explicit_provider:
        lowered = explicit_provider.strip().lower()
        for candidate in Provider:
            if candidate.value == lowered:
                return candidate

    # JSON-RPC MCP tools/list response
    if (
        "jsonrpc" in payload
        and isinstance(payload.get("result"), dict)
        and "tools" in payload["result"]
    ):
        return Provider.MCP

    # Standalone MCP or tool manifest without conversation messages
    has_conversation = any(
        k in payload for k in ("messages", "contents", "input", "prompt", "system")
    )
    if "tools" in payload and not has_conversation:
        tools = payload.get("tools")
        if isinstance(tools, list) and (
            not tools
            or any(
                isinstance(t, dict) and ("inputSchema" in t or "input_schema" in t or "name" in t)
                for t in tools
            )
        ):
            return Provider.MCP

    model = str(payload.get("model") or "").lower()
    if "claude" in model:
        return Provider.ANTHROPIC
    if "gemini" in model:
        return Provider.GEMINI

    if any(k in payload for k in ("contents", "system_instruction", "systemInstruction")):
        return Provider.GEMINI

    tools = payload.get("tools")
    if isinstance(tools, list) and tools and isinstance(tools[0], dict):
        first_tool = tools[0]
        if "functionDeclarations" in first_tool or "function_declarations" in first_tool:
            return Provider.GEMINI
        if "input_schema" in first_tool:
            return Provider.ANTHROPIC
        if "inputSchema" in first_tool and not has_conversation:
            return Provider.MCP

    if "system" in payload and isinstance(payload.get("messages"), list):
        return Provider.ANTHROPIC

    # Inspect message content blocks for Anthropic-specific types
    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                for block in msg["content"]:
                    if isinstance(block, dict) and block.get("type") in (
                        "tool_use",
                        "tool_result",
                        "thinking",
                    ):
                        return Provider.ANTHROPIC

    if any(k in payload for k in ("messages", "input", "instructions", "functions")):
        return Provider.OPENAI

    return Provider.GENERIC


def _parse_tool_definition(
    tool_obj: dict[str, Any],
    idx: int,
    turn_index: int,
    model: str,
) -> tuple[str, ContextSegment]:
    """Normalize an OpenAI, Anthropic, Gemini, or MCP tool definition."""
    if tool_obj.get("type") == "function" and isinstance(tool_obj.get("function"), dict):
        fn = tool_obj["function"]
        name = str(fn.get("name") or f"tool_{idx}")
        desc = str(fn.get("description") or "")
        params = fn.get("parameters") or {}
    else:
        name = str(tool_obj.get("name") or f"tool_{idx}")
        desc = str(tool_obj.get("description") or "")
        params = (
            tool_obj.get("inputSchema")
            or tool_obj.get("input_schema")
            or tool_obj.get("parameters")
            or {}
        )

    seg = _make_segment(
        seg_id=f"t{turn_index}-tool-{idx}-{name}",
        category=SegmentCategory.TOOL_SCHEMA,
        label=f"tool:{name}",
        raw_content=tool_obj,
        model=model,
        tool_name=name,
        is_structured=True,
        metadata={
            "description_length": len(desc),
            "parameter_count": _extract_param_count(params),
        },
    )
    return name, seg


def _parse_mcp_manifest(
    payload: dict[str, Any],
    turn_index: int,
    model: str,
    timestamp: str | None = None,
) -> TurnRecord:
    """Parse an MCP tools/list response or standalone tool manifest."""
    raw_tools = (
        payload.get("result", {}).get("tools", [])
        if "result" in payload and isinstance(payload.get("result"), dict)
        else payload.get("tools", [])
    )
    segments: list[ContextSegment] = []
    defined_tools: list[str] = []
    for idx, tool_obj in enumerate(raw_tools):
        if not isinstance(tool_obj, dict):
            continue
        name, seg = _parse_tool_definition(tool_obj, idx, turn_index, model)
        defined_tools.append(name)
        segments.append(seg)

    return TurnRecord(
        turn_index=turn_index,
        timestamp=timestamp,
        provider=Provider.MCP,
        model=model,
        segments=segments,
        defined_tools=defined_tools,
    )


def _parse_openai_turn(
    request: dict[str, Any],
    response: dict[str, Any] | None,
    turn_index: int,
    model: str,
    timestamp: str | None,
    latency_ms: float | None,
) -> TurnRecord:
    """Parse OpenAI Chat Completions or Responses API request/response pair."""
    segments: list[ContextSegment] = []
    output_segments: list[ContextSegment] = []
    defined_tools: list[str] = []
    invoked_tools: list[str] = []
    call_id_to_name: dict[str, str] = {}

    # Top-level Responses API instructions
    instructions = request.get("instructions")
    if instructions:
        segments.append(
            _make_segment(
                f"t{turn_index}-instructions",
                SegmentCategory.SYSTEM_PROMPT,
                "instructions",
                instructions,
                model,
                role="system",
            )
        )

    # Tools & legacy functions
    raw_tools = list(request.get("tools") or [])
    for fn in request.get("functions") or []:
        if isinstance(fn, dict):
            raw_tools.append({"type": "function", "function": fn})

    for idx, tool_obj in enumerate(raw_tools):
        if isinstance(tool_obj, dict):
            name, seg = _parse_tool_definition(tool_obj, idx, turn_index, model)
            defined_tools.append(name)
            segments.append(seg)

    # Messages (Chat Completions) or input items (Responses API)
    items = request.get("messages")
    if items is None:
        raw_input = request.get("input")
        if isinstance(raw_input, str):
            items = [{"role": "user", "content": raw_input}]
        elif isinstance(raw_input, list):
            items = raw_input
        else:
            items = []

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue

        item_type = item.get("type")
        if item_type == "function_call":
            t_name = str(item.get("name") or "unknown_tool")
            call_id = str(item.get("call_id") or item.get("id") or "")
            if call_id:
                call_id_to_name[call_id] = t_name
            invoked_tools.append(t_name)
            segments.append(
                _make_segment(
                    f"t{turn_index}-msg-{idx}-call",
                    SegmentCategory.TOOL_CALL,
                    f"call:{t_name}",
                    {"name": t_name, "arguments": item.get("arguments", "")},
                    model,
                    tool_name=t_name,
                    role="assistant",
                    is_structured=True,
                )
            )
            continue

        if item_type == "function_call_output":
            call_id = str(item.get("call_id") or "")
            t_name = call_id_to_name.get(call_id) or str(item.get("name") or "tool_output")
            segments.append(
                _make_segment(
                    f"t{turn_index}-msg-{idx}-out",
                    SegmentCategory.TOOL_OUTPUT,
                    f"output:{t_name}",
                    item.get("output", ""),
                    model,
                    tool_name=t_name,
                    role="tool",
                )
            )
            continue

        if item_type == "reasoning":
            segments.append(
                _make_segment(
                    f"t{turn_index}-msg-{idx}-reasoning",
                    SegmentCategory.REASONING,
                    f"reasoning[{idx}]",
                    item.get("summary") or item,
                    model,
                    role="assistant",
                )
            )
            continue

        role = str(item.get("role") or "user").lower()
        content = item.get("content")

        if role in ("system", "developer"):
            if content:
                segments.append(
                    _make_segment(
                        f"t{turn_index}-msg-{idx}-sys",
                        SegmentCategory.SYSTEM_PROMPT,
                        f"{role}[{idx}]",
                        content,
                        model,
                        role=role,
                    )
                )
        elif role == "user":
            if isinstance(content, list):
                text_parts: list[str] = []
                for p_idx, part in enumerate(content):
                    if isinstance(part, dict) and part.get("type") in (
                        "image_url",
                        "input_image",
                        "input_audio",
                        "file",
                    ):
                        segments.append(
                            _make_segment(
                                f"t{turn_index}-msg-{idx}-media-{p_idx}",
                                SegmentCategory.MEDIA_ATTACHMENT,
                                f"media[{idx}.{p_idx}]",
                                part,
                                model,
                                role="user",
                                is_structured=True,
                            )
                        )
                    elif isinstance(part, dict) and "text" in part:
                        text_parts.append(str(part["text"]))
                    else:
                        text_parts.append(serialize_for_token_count(part))
                if text_parts:
                    segments.append(
                        _make_segment(
                            f"t{turn_index}-msg-{idx}-user",
                            SegmentCategory.USER_MESSAGE,
                            f"user[{idx}]",
                            "\n".join(text_parts),
                            model,
                            role="user",
                        )
                    )
            elif content is not None:
                segments.append(
                    _make_segment(
                        f"t{turn_index}-msg-{idx}-user",
                        SegmentCategory.USER_MESSAGE,
                        f"user[{idx}]",
                        content,
                        model,
                        role="user",
                    )
                )
        elif role == "assistant":
            reasoning = item.get("reasoning_content") or item.get("reasoning")
            if reasoning:
                segments.append(
                    _make_segment(
                        f"t{turn_index}-msg-{idx}-think",
                        SegmentCategory.REASONING,
                        f"reasoning[{idx}]",
                        reasoning,
                        model,
                        role="assistant",
                    )
                )
            if content:
                segments.append(
                    _make_segment(
                        f"t{turn_index}-msg-{idx}-asst",
                        SegmentCategory.ASSISTANT_MESSAGE,
                        f"assistant[{idx}]",
                        content,
                        model,
                        role="assistant",
                    )
                )
            for tc_idx, tc in enumerate(item.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or tc.get("name") or "unknown_tool")
                tc_id = str(tc.get("id") or "")
                if tc_id:
                    call_id_to_name[tc_id] = t_name
                invoked_tools.append(t_name)
                segments.append(
                    _make_segment(
                        f"t{turn_index}-msg-{idx}-tc-{tc_idx}",
                        SegmentCategory.TOOL_CALL,
                        f"call:{t_name}",
                        tc,
                        model,
                        tool_name=t_name,
                        role="assistant",
                        is_structured=True,
                    )
                )
            if isinstance(item.get("function_call"), dict):
                fc = item["function_call"]
                t_name = str(fc.get("name") or "unknown_tool")
                invoked_tools.append(t_name)
                segments.append(
                    _make_segment(
                        f"t{turn_index}-msg-{idx}-fc",
                        SegmentCategory.TOOL_CALL,
                        f"call:{t_name}",
                        fc,
                        model,
                        tool_name=t_name,
                        role="assistant",
                        is_structured=True,
                    )
                )
        elif role in ("tool", "function"):
            tc_id = str(item.get("tool_call_id") or "")
            t_name = str(item.get("name") or call_id_to_name.get(tc_id) or "tool")
            segments.append(
                _make_segment(
                    f"t{turn_index}-msg-{idx}-toolout",
                    SegmentCategory.TOOL_OUTPUT,
                    f"output:{t_name}",
                    content if content is not None else "",
                    model,
                    tool_name=t_name,
                    role=role,
                )
            )

    # Parse response if present
    rep_in: int | None = None
    rep_out: int | None = None
    rep_cached: int | None = None
    if isinstance(response, dict):
        usage = response.get("usage")
        if isinstance(usage, dict):
            rep_in = usage.get("prompt_tokens") or usage.get("input_tokens")
            rep_out = usage.get("completion_tokens") or usage.get("output_tokens")
            details = (
                usage.get("prompt_tokens_details")
                or usage.get("input_tokens_details")
                or {}
            )
            if isinstance(details, dict):
                rep_cached = details.get("cached_tokens")

        for c_idx, choice in enumerate(response.get("choices") or []):
            if not isinstance(choice, dict):
                continue
            msg = choice.get("message") or choice.get("delta") or {}
            if not isinstance(msg, dict):
                continue
            if msg.get("reasoning_content"):
                output_segments.append(
                    _make_segment(
                        f"t{turn_index}-resp-{c_idx}-think",
                        SegmentCategory.REASONING,
                        "response:reasoning",
                        msg["reasoning_content"],
                        model,
                        role="assistant",
                    )
                )
            if msg.get("content"):
                output_segments.append(
                    _make_segment(
                        f"t{turn_index}-resp-{c_idx}-text",
                        SegmentCategory.ASSISTANT_MESSAGE,
                        "response:text",
                        msg["content"],
                        model,
                        role="assistant",
                    )
                )
            for tc_idx, tc in enumerate(msg.get("tool_calls") or []):
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    t_name = str(fn.get("name") or tc.get("name") or "unknown_tool")
                    invoked_tools.append(t_name)
                    output_segments.append(
                        _make_segment(
                            f"t{turn_index}-resp-{c_idx}-tc-{tc_idx}",
                            SegmentCategory.TOOL_CALL,
                            f"response:call:{t_name}",
                            tc,
                            model,
                            tool_name=t_name,
                            role="assistant",
                            is_structured=True,
                        )
                    )

        for o_idx, out_item in enumerate(response.get("output") or []):
            if not isinstance(out_item, dict):
                continue
            o_type = out_item.get("type")
            if o_type == "function_call":
                t_name = str(out_item.get("name") or "unknown_tool")
                invoked_tools.append(t_name)
                output_segments.append(
                    _make_segment(
                        f"t{turn_index}-resp-out-{o_idx}",
                        SegmentCategory.TOOL_CALL,
                        f"response:call:{t_name}",
                        out_item,
                        model,
                        tool_name=t_name,
                        role="assistant",
                        is_structured=True,
                    )
                )
            elif o_type == "reasoning":
                output_segments.append(
                    _make_segment(
                        f"t{turn_index}-resp-out-{o_idx}",
                        SegmentCategory.REASONING,
                        "response:reasoning",
                        out_item,
                        model,
                        role="assistant",
                    )
                )
            else:
                output_segments.append(
                    _make_segment(
                        f"t{turn_index}-resp-out-{o_idx}",
                        SegmentCategory.ASSISTANT_MESSAGE,
                        "response:text",
                        out_item.get("content") or out_item,
                        model,
                        role="assistant",
                    )
                )

    return TurnRecord(
        turn_index=turn_index,
        timestamp=timestamp,
        provider=Provider.OPENAI,
        model=model,
        segments=segments,
        output_segments=output_segments,
        defined_tools=defined_tools,
        invoked_tools=invoked_tools,
        reported_input_tokens=rep_in,
        reported_output_tokens=rep_out,
        reported_cached_tokens=rep_cached,
        latency_ms=latency_ms,
    )


def _parse_anthropic_blocks(
    blocks: Any,
    role: str,
    prefix: str,
    model: str,
    tool_use_id_to_name: dict[str, str],
    invoked_tools: list[str],
) -> list[ContextSegment]:
    """Parse Anthropic string or content-block array into ContextSegments."""
    if isinstance(blocks, str):
        cat = (
            SegmentCategory.USER_MESSAGE
            if role == "user"
            else SegmentCategory.ASSISTANT_MESSAGE
        )
        return [_make_segment(f"{prefix}-text", cat, role, blocks, model, role=role)]

    if not isinstance(blocks, list):
        return []

    segs: list[ContextSegment] = []
    for b_idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        b_type = block.get("type")
        if b_type == "text":
            cat = (
                SegmentCategory.USER_MESSAGE
                if role == "user"
                else SegmentCategory.ASSISTANT_MESSAGE
            )
            segs.append(
                _make_segment(
                    f"{prefix}-{b_idx}-text",
                    cat,
                    f"{role}[{b_idx}]",
                    block.get("text", ""),
                    model,
                    role=role,
                )
            )
        elif b_type in ("thinking", "redacted_thinking"):
            segs.append(
                _make_segment(
                    f"{prefix}-{b_idx}-think",
                    SegmentCategory.REASONING,
                    f"thinking[{b_idx}]",
                    block.get("thinking") or block.get("data") or "",
                    model,
                    role="assistant",
                )
            )
        elif b_type == "tool_use":
            t_name = str(block.get("name") or "unknown_tool")
            tu_id = str(block.get("id") or "")
            if tu_id:
                tool_use_id_to_name[tu_id] = t_name
            invoked_tools.append(t_name)
            segs.append(
                _make_segment(
                    f"{prefix}-{b_idx}-tooluse",
                    SegmentCategory.TOOL_CALL,
                    f"call:{t_name}",
                    block,
                    model,
                    tool_name=t_name,
                    role="assistant",
                    is_structured=True,
                )
            )
        elif b_type == "tool_result":
            tu_id = str(block.get("tool_use_id") or "")
            t_name = tool_use_id_to_name.get(tu_id) or str(block.get("name") or "tool")
            segs.append(
                _make_segment(
                    f"{prefix}-{b_idx}-toolres",
                    SegmentCategory.TOOL_OUTPUT,
                    f"output:{t_name}",
                    block.get("content", ""),
                    model,
                    tool_name=t_name,
                    role="user",
                )
            )
        elif b_type in ("image", "document"):
            segs.append(
                _make_segment(
                    f"{prefix}-{b_idx}-media",
                    SegmentCategory.MEDIA_ATTACHMENT,
                    f"{b_type}[{b_idx}]",
                    block,
                    model,
                    role=role,
                    is_structured=True,
                )
            )
    return segs


def _parse_anthropic_turn(
    request: dict[str, Any],
    response: dict[str, Any] | None,
    turn_index: int,
    model: str,
    timestamp: str | None,
    latency_ms: float | None,
) -> TurnRecord:
    """Parse an Anthropic Messages API request/response turn."""
    segments: list[ContextSegment] = []
    output_segments: list[ContextSegment] = []
    defined_tools: list[str] = []
    invoked_tools: list[str] = []
    tool_use_id_to_name: dict[str, str] = {}

    system_val = request.get("system")
    if isinstance(system_val, str) and system_val:
        segments.append(
            _make_segment(
                f"t{turn_index}-system",
                SegmentCategory.SYSTEM_PROMPT,
                "system",
                system_val,
                model,
                role="system",
            )
        )
    elif isinstance(system_val, list):
        sys_texts = [
            str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in system_val
        ]
        joined = "\n".join(t for t in sys_texts if t)
        if joined:
            segments.append(
                _make_segment(
                    f"t{turn_index}-system",
                    SegmentCategory.SYSTEM_PROMPT,
                    "system",
                    joined,
                    model,
                    role="system",
                )
            )

    for idx, tool_obj in enumerate(request.get("tools") or []):
        if isinstance(tool_obj, dict):
            name, seg = _parse_tool_definition(tool_obj, idx, turn_index, model)
            defined_tools.append(name)
            segments.append(seg)

    for m_idx, msg in enumerate(request.get("messages") or []):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        segments.extend(
            _parse_anthropic_blocks(
                msg.get("content"),
                role,
                f"t{turn_index}-m{m_idx}",
                model,
                tool_use_id_to_name,
                invoked_tools,
            )
        )

    rep_in: int | None = None
    rep_out: int | None = None
    rep_cached: int | None = None
    if isinstance(response, dict):
        usage = response.get("usage")
        if isinstance(usage, dict):
            base_in = int(usage.get("input_tokens") or 0)
            cache_read = int(usage.get("cache_read_input_tokens") or 0)
            cache_create = int(usage.get("cache_creation_input_tokens") or 0)
            if base_in or cache_read or cache_create:
                rep_in = base_in + cache_read + cache_create
            rep_cached = cache_read or None
            rep_out = usage.get("output_tokens")

        output_segments.extend(
            _parse_anthropic_blocks(
                response.get("content"),
                "assistant",
                f"t{turn_index}-resp",
                model,
                tool_use_id_to_name,
                invoked_tools,
            )
        )

    return TurnRecord(
        turn_index=turn_index,
        timestamp=timestamp,
        provider=Provider.ANTHROPIC,
        model=model,
        segments=segments,
        output_segments=output_segments,
        defined_tools=defined_tools,
        invoked_tools=invoked_tools,
        reported_input_tokens=rep_in,
        reported_output_tokens=rep_out,
        reported_cached_tokens=rep_cached,
        latency_ms=latency_ms,
    )


def _parse_gemini_parts(
    parts: Any,
    role: str,
    prefix: str,
    model: str,
    invoked_tools: list[str],
) -> list[ContextSegment]:
    """Parse Gemini content parts into ContextSegments."""
    if not isinstance(parts, list):
        return []
    segs: list[ContextSegment] = []
    for p_idx, part in enumerate(parts):
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True and "text" in part:
            segs.append(
                _make_segment(
                    f"{prefix}-{p_idx}-thought",
                    SegmentCategory.REASONING,
                    f"thought[{p_idx}]",
                    part["text"],
                    model,
                    role="model",
                )
            )
        elif "text" in part:
            cat = (
                SegmentCategory.SYSTEM_PROMPT
                if role == "system"
                else SegmentCategory.USER_MESSAGE
                if role == "user"
                else SegmentCategory.ASSISTANT_MESSAGE
            )
            segs.append(
                _make_segment(
                    f"{prefix}-{p_idx}-text",
                    cat,
                    f"{role}[{p_idx}]",
                    part["text"],
                    model,
                    role=role,
                )
            )
        elif "functionCall" in part or "function_call" in part:
            fc = part.get("functionCall") or part.get("function_call") or {}
            t_name = str(fc.get("name") or "unknown_tool")
            invoked_tools.append(t_name)
            segs.append(
                _make_segment(
                    f"{prefix}-{p_idx}-fc",
                    SegmentCategory.TOOL_CALL,
                    f"call:{t_name}",
                    fc,
                    model,
                    tool_name=t_name,
                    role="model",
                    is_structured=True,
                )
            )
        elif "functionResponse" in part or "function_response" in part:
            fr = part.get("functionResponse") or part.get("function_response") or {}
            t_name = str(fr.get("name") or "tool")
            segs.append(
                _make_segment(
                    f"{prefix}-{p_idx}-fr",
                    SegmentCategory.TOOL_OUTPUT,
                    f"output:{t_name}",
                    fr.get("response") if "response" in fr else fr,
                    model,
                    tool_name=t_name,
                    role="tool",
                )
            )
        elif any(k in part for k in ("inlineData", "inline_data", "fileData", "file_data")):
            segs.append(
                _make_segment(
                    f"{prefix}-{p_idx}-media",
                    SegmentCategory.MEDIA_ATTACHMENT,
                    f"media[{p_idx}]",
                    part,
                    model,
                    role=role,
                    is_structured=True,
                )
            )
    return segs


def _parse_gemini_turn(
    request: dict[str, Any],
    response: dict[str, Any] | None,
    turn_index: int,
    model: str,
    timestamp: str | None,
    latency_ms: float | None,
) -> TurnRecord:
    """Parse a Google Gemini generateContent request/response turn."""
    segments: list[ContextSegment] = []
    output_segments: list[ContextSegment] = []
    defined_tools: list[str] = []
    invoked_tools: list[str] = []

    sys_inst = request.get("system_instruction") or request.get("systemInstruction")
    if isinstance(sys_inst, str) and sys_inst:
        segments.append(
            _make_segment(
                f"t{turn_index}-sys",
                SegmentCategory.SYSTEM_PROMPT,
                "system_instruction",
                sys_inst,
                model,
                role="system",
            )
        )
    elif isinstance(sys_inst, dict):
        segments.extend(
            _parse_gemini_parts(
                sys_inst.get("parts"), "system", f"t{turn_index}-sys", model, invoked_tools
            )
        )

    t_counter = 0
    for tool_group in request.get("tools") or []:
        if not isinstance(tool_group, dict):
            continue
        decls = (
            tool_group.get("functionDeclarations")
            or tool_group.get("function_declarations")
            or []
        )
        if decls:
            for decl in decls:
                if isinstance(decl, dict):
                    name, seg = _parse_tool_definition(decl, t_counter, turn_index, model)
                    defined_tools.append(name)
                    segments.append(seg)
                    t_counter += 1
        else:
            name, seg = _parse_tool_definition(tool_group, t_counter, turn_index, model)
            defined_tools.append(name)
            segments.append(seg)
            t_counter += 1

    for c_idx, content in enumerate(request.get("contents") or []):
        if not isinstance(content, dict):
            continue
        role = str(content.get("role") or "user").lower()
        segments.extend(
            _parse_gemini_parts(
                content.get("parts"),
                role,
                f"t{turn_index}-c{c_idx}",
                model,
                invoked_tools,
            )
        )

    rep_in: int | None = None
    rep_out: int | None = None
    rep_cached: int | None = None
    if isinstance(response, dict):
        usage = response.get("usageMetadata") or response.get("usage_metadata")
        if isinstance(usage, dict):
            rep_in = usage.get("promptTokenCount") or usage.get("prompt_token_count")
            rep_out = usage.get("candidatesTokenCount") or usage.get("candidates_token_count")
            rep_cached = (
                usage.get("cachedContentTokenCount")
                or usage.get("cached_content_token_count")
            )

        for cand_idx, cand in enumerate(response.get("candidates") or []):
            if isinstance(cand, dict) and isinstance(cand.get("content"), dict):
                output_segments.extend(
                    _parse_gemini_parts(
                        cand["content"].get("parts"),
                        "model",
                        f"t{turn_index}-resp{cand_idx}",
                        model,
                        invoked_tools,
                    )
                )

    return TurnRecord(
        turn_index=turn_index,
        timestamp=timestamp,
        provider=Provider.GEMINI,
        model=model,
        segments=segments,
        output_segments=output_segments,
        defined_tools=defined_tools,
        invoked_tools=invoked_tools,
        reported_input_tokens=rep_in,
        reported_output_tokens=rep_out,
        reported_cached_tokens=rep_cached,
        latency_ms=latency_ms,
    )


def parse_turn_object(
    obj: dict[str, Any],
    turn_index: int = 1,
    default_model: str | None = None,
) -> TurnRecord:
    """Parse a single JSON turn object (either raw request or request/response envelope)."""
    if "request" in obj and isinstance(obj["request"], dict):
        request = obj["request"]
        response = obj.get("response") if isinstance(obj.get("response"), dict) else None
        explicit_provider = obj.get("provider")
        timestamp = obj.get("timestamp")
        latency_ms = obj.get("latency_ms")
    else:
        request = obj
        response = obj.get("response") if isinstance(obj.get("response"), dict) else None
        explicit_provider = obj.get("provider")
        timestamp = obj.get("timestamp")
        latency_ms = obj.get("latency_ms")

    provider = detect_provider(request, explicit_provider=explicit_provider)

    default_by_provider = {
        Provider.OPENAI: "gpt-4o",
        Provider.ANTHROPIC: "claude-sonnet-4",
        Provider.GEMINI: "gemini-2.5-pro",
        Provider.MCP: "claude-sonnet-4",
        Provider.GENERIC: "gpt-4o",
    }
    model = str(
        request.get("model")
        or obj.get("model")
        or default_model
        or default_by_provider[provider]
    )

    if provider == Provider.MCP:
        return _parse_mcp_manifest(request, turn_index, model, timestamp=timestamp)
    if provider == Provider.ANTHROPIC:
        return _parse_anthropic_turn(request, response, turn_index, model, timestamp, latency_ms)
    if provider == Provider.GEMINI:
        return _parse_gemini_turn(request, response, turn_index, model, timestamp, latency_ms)
    return _parse_openai_turn(request, response, turn_index, model, timestamp, latency_ms)


def parse_trace_text(
    raw_text: str,
    *,
    default_model: str | None = None,
) -> list[TurnRecord]:
    """Parse a JSON or JSONL payload/trace string into normalized TurnRecords."""
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Trace input is empty.")

    # Attempt single JSON document first
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        # Fallback to JSONL (newline-delimited JSON)
        records: list[TurnRecord] = []
        for line_no, line in enumerate(stripped.splitlines(), start=1):
            clean = line.strip()
            if not clean:
                continue
            item = json.loads(clean)
            if not isinstance(item, dict):
                raise TypeError(f"JSONL line {line_no} must be a JSON object.") from None
            records.append(
                parse_turn_object(item, turn_index=len(records) + 1, default_model=default_model)
            )
        if not records:
            raise ValueError("No valid JSONL records found.") from None
        return records

    if isinstance(parsed, list):
        if parsed and all(
            isinstance(x, dict) and ("inputSchema" in x or "input_schema" in x) for x in parsed
        ):
            return [
                parse_turn_object({"tools": parsed}, turn_index=1, default_model=default_model)
            ]
        return [
            parse_turn_object(item, turn_index=idx + 1, default_model=default_model)
            for idx, item in enumerate(parsed)
            if isinstance(item, dict)
        ]

    if isinstance(parsed, dict):
        if isinstance(parsed.get("turns"), list):
            return [
                parse_turn_object(item, turn_index=idx + 1, default_model=default_model)
                for idx, item in enumerate(parsed["turns"])
                if isinstance(item, dict)
            ]
        return [parse_turn_object(parsed, turn_index=1, default_model=default_model)]

    raise ValueError("Unsupported JSON trace root structure.")


def parse_trace_file(path: str | Path, *, default_model: str | None = None) -> list[TurnRecord]:
    """Read and parse a JSON or JSONL file from disk."""
    file_path = Path(path)
    content = file_path.read_text(encoding="utf-8")
    return parse_trace_text(content, default_model=default_model)
