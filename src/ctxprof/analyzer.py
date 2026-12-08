"""Context window profiling and automated token-waste diagnostics engine."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from ctxprof.models import (
    ContextSegment,
    DiagnosticFinding,
    Provider,
    SegmentCategory,
    SessionProfile,
    Severity,
    ToolFootprint,
    TurnProfile,
    TurnRecord,
)
from ctxprof.parsers import parse_trace_file, parse_trace_text
from ctxprof.pricing import estimate_cost_usd, estimate_input_savings_usd, resolve_model_spec

VERBOSE_SCHEMA_WARN_TOKENS = 350
VERBOSE_SCHEMA_CRIT_TOKENS = 700
TARGET_LEAN_SCHEMA_TOKENS = 180

OVERSIZED_OUTPUT_WARN_TOKENS = 1_200
OVERSIZED_OUTPUT_CRIT_TOKENS = 3_000

DUPLICATE_MIN_TOKENS = 120


def _content_fingerprint(text: str) -> str:
    """Compute stable SHA-256 prefix for deduplicating echoed history segments."""
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _build_turn_profiles(records: list[TurnRecord], model_override: str | None) -> list[TurnProfile]:
    """Convert raw TurnRecords into TurnProfiles with per-category breakdowns."""
    profiles: list[TurnProfile] = []
    prev_input = 0

    for rec in records:
        effective_model = model_override or rec.model
        spec = resolve_model_spec(effective_model)

        cat_tokens: dict[str, int] = {cat.value: 0 for cat in SegmentCategory}
        for seg in rec.segments:
            cat_tokens[seg.category.value] = cat_tokens.get(seg.category.value, 0) + seg.tokens

        computed_input = sum(cat_tokens.values())
        input_tokens = computed_input if computed_input > 0 else (rec.reported_input_tokens or 0)

        computed_output = sum(seg.tokens for seg in rec.output_segments)
        output_tokens = (
            rec.reported_output_tokens
            if rec.reported_output_tokens is not None
            else computed_output
        )
        cached_tokens = rec.reported_cached_tokens or 0

        utilization_pct = (
            round((input_tokens / spec.context_window) * 100, 2)
            if spec.context_window > 0
            else 0.0
        )
        cost_usd = estimate_cost_usd(
            effective_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )
        delta_input = input_tokens - prev_input if profiles else input_tokens
        prev_input = input_tokens

        profiles.append(
            TurnProfile(
                turn_index=rec.turn_index,
                timestamp=rec.timestamp,
                provider=rec.provider,
                model=effective_model,
                context_window_limit=spec.context_window,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
                utilization_pct=utilization_pct,
                estimated_cost_usd=cost_usd,
                delta_input_tokens=delta_input,
                latency_ms=rec.latency_ms,
                category_tokens={k: v for k, v in cat_tokens.items() if v > 0},
                segments=rec.segments,
                output_segments=rec.output_segments,
                defined_tools=rec.defined_tools,
                invoked_tools=rec.invoked_tools,
            )
        )
    return profiles


def _aggregate_tool_footprints(
    turns: list[TurnProfile],
    is_static_mcp: bool,
) -> list[ToolFootprint]:
    """Aggregate tool schema costs, deduplicated invocation counts, and output volume."""
    schema_tokens_by_tool: dict[str, int] = {}
    turns_present: Counter[str] = Counter()
    cumulative_schema: Counter[str] = Counter()
    desc_len_by_tool: dict[str, int] = {}
    param_cnt_by_tool: dict[str, int] = {}

    seen_call_fingerprints: set[str] = set()
    call_counts: Counter[str] = Counter()

    seen_output_fingerprints: set[str] = set()
    output_tokens_by_tool: Counter[str] = Counter()

    all_tool_names: set[str] = set()

    for turn in turns:
        present_in_turn: set[str] = set()
        for seg in turn.segments:
            if seg.category == SegmentCategory.TOOL_SCHEMA and seg.tool_name:
                t_name = seg.tool_name
                all_tool_names.add(t_name)
                present_in_turn.add(t_name)
                schema_tokens_by_tool[t_name] = max(
                    schema_tokens_by_tool.get(t_name, 0), seg.tokens
                )
                cumulative_schema[t_name] += seg.tokens
                desc_len_by_tool[t_name] = max(
                    desc_len_by_tool.get(t_name, 0),
                    int(seg.metadata.get("description_length", 0)),
                )
                param_cnt_by_tool[t_name] = max(
                    param_cnt_by_tool.get(t_name, 0),
                    int(seg.metadata.get("parameter_count", 0)),
                )
            elif seg.category == SegmentCategory.TOOL_CALL and seg.tool_name:
                all_tool_names.add(seg.tool_name)
                fp = f"{seg.tool_name}:{_content_fingerprint(seg.content)}"
                if fp not in seen_call_fingerprints:
                    seen_call_fingerprints.add(fp)
                    call_counts[seg.tool_name] += 1
            elif seg.category == SegmentCategory.TOOL_OUTPUT and seg.tool_name:
                all_tool_names.add(seg.tool_name)
                fp = f"{seg.tool_name}:{_content_fingerprint(seg.content)}"
                if fp not in seen_output_fingerprints:
                    seen_output_fingerprints.add(fp)
                    output_tokens_by_tool[seg.tool_name] += seg.tokens

        for seg in turn.output_segments:
            if seg.category == SegmentCategory.TOOL_CALL and seg.tool_name:
                all_tool_names.add(seg.tool_name)
                fp = f"{seg.tool_name}:{_content_fingerprint(seg.content)}"
                if fp not in seen_call_fingerprints:
                    seen_call_fingerprints.add(fp)
                    call_counts[seg.tool_name] += 1

        for t_name in present_in_turn:
            turns_present[t_name] += 1

    footprints: list[ToolFootprint] = []
    for name in all_tool_names:
        calls = call_counts[name]
        present = turns_present[name]
        footprints.append(
            ToolFootprint(
                name=name,
                schema_tokens=schema_tokens_by_tool.get(name, 0),
                turns_present=present,
                cumulative_schema_tokens=cumulative_schema[name],
                call_count=calls,
                output_tokens_total=output_tokens_by_tool[name],
                description_length=desc_len_by_tool.get(name, 0),
                parameter_count=param_cnt_by_tool.get(name, 0),
                unused=(not is_static_mcp and present > 0 and calls == 0),
            )
        )

    footprints.sort(
        key=lambda t: (t.cumulative_schema_tokens + t.output_tokens_total, t.schema_tokens),
        reverse=True,
    )
    return footprints


def _run_diagnostics(
    turns: list[TurnProfile],
    tools: list[ToolFootprint],
    primary_model: str,
    is_static_mcp: bool,
    cumulative_input_tokens: int,
    cumulative_cached_tokens: int,
) -> tuple[list[DiagnosticFinding], int]:
    """Detect token waste patterns and return findings plus deduplicated token savings."""
    findings: list[DiagnosticFinding] = []
    unused_tool_names: set[str] = set()
    total_estimated_savings = 0

    # 1. Unused Tool Schemas (non-static sessions)
    if not is_static_mcp:
        unused_tools = [t for t in tools if t.unused and t.cumulative_schema_tokens > 0]
        unused_tokens = sum(t.cumulative_schema_tokens for t in unused_tools)
        unused_share = (
            (unused_tokens / cumulative_input_tokens) if cumulative_input_tokens > 0 else 0.0
        )
        if unused_tools and (unused_tokens >= 300 or unused_share >= 0.15):
            unused_tool_names = {t.name for t in unused_tools}
            sev = (
                Severity.CRITICAL
                if (unused_tokens >= 4_000 or unused_share >= 0.35)
                else Severity.WARNING
            )
            top_names = ", ".join(
                f"`{t.name}` ({t.cumulative_schema_tokens:,} tok)" for t in unused_tools[:4]
            )
            findings.append(
                DiagnosticFinding(
                    code="UNUSED_TOOL_SCHEMAS",
                    severity=sev,
                    title=f"{len(unused_tools)} defined tool(s) were never invoked",
                    description=(
                        f"Unused tool definitions consumed {unused_tokens:,} cumulative tokens "
                        f"({unused_share * 100:.1f}% of total input context). "
                        f"Heaviest unused: {top_names}."
                    ),
                    recommendation=(
                        "Load MCP/tool schemas lazily via a router or semantic tool-search step, "
                        "or prune tools unrelated to the agent's active sub-task."
                    ),
                    estimated_token_savings=unused_tokens,
                    estimated_cost_savings_usd=estimate_input_savings_usd(
                        primary_model, unused_tokens
                    ),
                    affected_turns=[t.turn_index for t in turns if t.defined_tools],
                )
            )
            total_estimated_savings += unused_tokens

    # 2. Verbose / Bloated Tool Schemas
    bloated_tools = [t for t in tools if t.schema_tokens >= VERBOSE_SCHEMA_WARN_TOKENS]
    if bloated_tools:
        has_crit = any(t.schema_tokens >= VERBOSE_SCHEMA_CRIT_TOKENS for t in bloated_tools)
        # Avoid double-counting savings already attributed to completely unused tools
        incremental_savings = sum(
            max(0, t.schema_tokens - TARGET_LEAN_SCHEMA_TOKENS) * max(1, t.turns_present)
            for t in bloated_tools
            if t.name not in unused_tool_names
        )
        raw_schema_savings = sum(
            max(0, t.schema_tokens - TARGET_LEAN_SCHEMA_TOKENS) * max(1, t.turns_present)
            for t in bloated_tools
        )
        top_bloated = ", ".join(
            f"`{t.name}` ({t.schema_tokens:,} tok/turn, {t.parameter_count} params)"
            for t in sorted(bloated_tools, key=lambda x: x.schema_tokens, reverse=True)[:4]
        )
        findings.append(
            DiagnosticFinding(
                code="VERBOSE_TOOL_SCHEMA",
                severity=Severity.CRITICAL if has_crit else Severity.WARNING,
                title=f"{len(bloated_tools)} tool schema(s) exceed lean token budget",
                description=(
                    f"Oversized JSON Schemas or multi-paragraph descriptions detected: "
                    f"{top_bloated}."
                ),
                recommendation=(
                    "Keep tool descriptions under 2 sentences, move long examples out of JSON "
                    "Schema descriptions, and flatten deeply nested optional parameters."
                ),
                estimated_token_savings=raw_schema_savings,
                estimated_cost_savings_usd=estimate_input_savings_usd(
                    primary_model, raw_schema_savings
                ),
                affected_turns=[t.turn_index for t in turns],
                target=bloated_tools[0].name,
            )
        )
        total_estimated_savings += incremental_savings

    # 3. Oversized Tool Outputs (tracking echo amplification across turns)
    output_occurrences: dict[str, list[tuple[int, ContextSegment]]] = {}
    for turn in turns:
        for seg in turn.segments:
            if seg.category == SegmentCategory.TOOL_OUTPUT and seg.tokens >= OVERSIZED_OUTPUT_WARN_TOKENS:
                fp = f"{seg.tool_name}:{_content_fingerprint(seg.content)}"
                output_occurrences.setdefault(fp, []).append((turn.turn_index, seg))

    for occurrences in output_occurrences.values():
        first_turn, sample_seg = occurrences[0]
        echo_turns = [t_idx for t_idx, _ in occurrences]
        cumulative_out_tok = sum(s.tokens for _, s in occurrences)
        savable = int(cumulative_out_tok * 0.70)
        sev = (
            Severity.CRITICAL
            if sample_seg.tokens >= OVERSIZED_OUTPUT_CRIT_TOKENS or len(echo_turns) >= 3
            else Severity.WARNING
        )
        findings.append(
            DiagnosticFinding(
                code="OVERSIZED_TOOL_OUTPUT",
                severity=sev,
                title=f"Large output from `{sample_seg.tool_name or sample_seg.label}` ({sample_seg.tokens:,} tok)",
                description=(
                    f"Tool output introduced in turn {first_turn} carries {sample_seg.tokens:,} tokens "
                    f"and is present across {len(echo_turns)} turn(s) "
                    f"({cumulative_out_tok:,} cumulative tokens)."
                ),
                recommendation=(
                    "Filter returned fields (avoid raw dumps / `SELECT *`), enforce pagination "
                    "or line-range limits, and compact stale tool outputs after consumption."
                ),
                estimated_token_savings=savable,
                estimated_cost_savings_usd=estimate_input_savings_usd(primary_model, savable),
                affected_turns=echo_turns,
                target=sample_seg.tool_name or sample_seg.label,
            )
        )
        total_estimated_savings += savable

    # 4. Duplicate Context Blocks within a single turn
    if turns:
        peak_turn = max(turns, key=lambda t: t.input_tokens)
        seen_blocks: dict[str, list[ContextSegment]] = {}
        for seg in peak_turn.segments:
            if seg.category == SegmentCategory.TOOL_SCHEMA or seg.tokens < DUPLICATE_MIN_TOKENS:
                continue
            fp = _content_fingerprint(seg.content)
            seen_blocks.setdefault(fp, []).append(seg)

        dup_tokens = 0
        dup_labels: list[str] = []
        for group in seen_blocks.values():
            if len(group) > 1:
                extra = sum(s.tokens for s in group[1:])
                dup_tokens += extra
                dup_labels.append(f"`{group[0].label}` (×{len(group)})")

        if dup_tokens > 0:
            findings.append(
                DiagnosticFinding(
                    code="DUPLICATE_CONTEXT",
                    severity=Severity.WARNING,
                    title=f"Duplicate content blocks inside turn {peak_turn.turn_index}",
                    description=(
                        f"Identical text blocks ({', '.join(dup_labels[:3])}) repeated in the "
                        f"same context window, wasting {dup_tokens:,} tokens."
                    ),
                    recommendation=(
                        "Deduplicate retrieved RAG chunks, cache file reads in agent state, "
                        "and avoid repeating system instructions inside user turns."
                    ),
                    estimated_token_savings=dup_tokens,
                    estimated_cost_savings_usd=estimate_input_savings_usd(
                        primary_model, dup_tokens
                    ),
                    affected_turns=[peak_turn.turn_index],
                )
            )
            total_estimated_savings += dup_tokens

    # 5. Uncached Multi-Turn Prefix Growth
    if len(turns) >= 3 and cumulative_cached_tokens == 0 and cumulative_input_tokens >= 2_500:
        repeated_prefix = sum(turns[i - 1].input_tokens for i in range(1, len(turns)))
        spec = resolve_model_spec(primary_model)
        uncached_price = (repeated_prefix / 1_000_000) * spec.input_per_1m_usd
        cached_price = (repeated_prefix / 1_000_000) * spec.cached_input_per_1m_usd
        cache_usd_savings = round(max(0.0, uncached_price - cached_price), 6)
        findings.append(
            DiagnosticFinding(
                code="UNCACHED_MULTI_TURN_PREFIX",
                severity=Severity.INFO,
                title=f"Zero prompt-cache hits across {len(turns)}-turn trajectory",
                description=(
                    f"Approximately {repeated_prefix:,} prefix tokens were re-processed at full "
                    f"input price across {len(turns)} sequential turns."
                ),
                recommendation=(
                    "Keep system prompts and tool definitions byte-identical at the prefix to "
                    "activate automatic/explicit Prompt Caching, and summarize older turns."
                ),
                estimated_token_savings=0,
                estimated_cost_savings_usd=cache_usd_savings,
                affected_turns=[t.turn_index for t in turns[1:]],
            )
        )

    # 6. Context Window Saturation Risk
    if turns:
        peak = max(turns, key=lambda t: t.utilization_pct)
        if peak.utilization_pct >= 85.0:
            findings.append(
                DiagnosticFinding(
                    code="CONTEXT_SATURATION_RISK",
                    severity=Severity.CRITICAL,
                    title=f"Context window near capacity ({peak.utilization_pct:.1f}%)",
                    description=(
                        f"Turn {peak.turn_index} reached {peak.input_tokens:,} / "
                        f"{peak.context_window_limit:,} tokens on `{peak.model}`."
                    ),
                    recommendation=(
                        "Trigger context compaction or sub-agent delegation before 70% window "
                        "utilization to prevent truncation errors and recall degradation."
                    ),
                    affected_turns=[peak.turn_index],
                )
            )
        elif peak.utilization_pct >= 60.0:
            findings.append(
                DiagnosticFinding(
                    code="CONTEXT_SATURATION_RISK",
                    severity=Severity.WARNING,
                    title=f"High context window utilization ({peak.utilization_pct:.1f}%)",
                    description=(
                        f"Turn {peak.turn_index} reached {peak.input_tokens:,} / "
                        f"{peak.context_window_limit:,} tokens, entering the 'lost-in-the-middle' "
                        "attention degradation zone."
                    ),
                    recommendation=(
                        "Compact completed tool-call subtrees or offload exploratory searches "
                        "to isolated sub-agents."
                    ),
                    affected_turns=[peak.turn_index],
                )
            )

    severity_rank = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.INFO: 2}
    findings.sort(
        key=lambda f: (severity_rank[f.severity], -f.estimated_token_savings)
    )
    capped_savings = min(total_estimated_savings, cumulative_input_tokens)
    return findings, capped_savings


def _compute_health_score(
    findings: list[DiagnosticFinding],
    savings_pct: float,
    peak_utilization_pct: float,
) -> int:
    """Compute an intuitive 0-100 Context Efficiency Score."""
    penalty = 0.0
    penalty += min(45.0, savings_pct * 0.65)
    for finding in findings:
        if finding.severity == Severity.CRITICAL:
            penalty += 14.0
        elif finding.severity == Severity.WARNING:
            penalty += 6.0
        else:
            penalty += 2.0
    if peak_utilization_pct >= 85.0:
        penalty += 12.0
    elif peak_utilization_pct >= 60.0:
        penalty += 5.0
    return max(0, min(100, round(100.0 - penalty)))


def analyze_records(
    records: list[TurnRecord],
    *,
    source_name: str = "trace",
    model_override: str | None = None,
) -> SessionProfile:
    """Profile normalized TurnRecords into a full SessionProfile with diagnostics."""
    if not records:
        raise ValueError("Cannot analyze an empty list of TurnRecords.")

    turns = _build_turn_profiles(records, model_override=model_override)
    primary_provider = turns[0].provider
    primary_model = turns[-1].model
    spec = resolve_model_spec(primary_model)
    is_static_mcp = primary_provider == Provider.MCP

    peak_turn = max(turns, key=lambda t: t.input_tokens)
    cumulative_in = sum(t.input_tokens for t in turns)
    cumulative_out = sum(t.output_tokens for t in turns)
    cumulative_cached = sum(t.cached_tokens for t in turns)
    total_cost = round(sum(t.estimated_cost_usd for t in turns), 6)

    category_totals: dict[str, int] = {}
    for turn in turns:
        for cat, tok in turn.category_tokens.items():
            category_totals[cat] = category_totals.get(cat, 0) + tok

    tools = _aggregate_tool_footprints(turns, is_static_mcp=is_static_mcp)
    findings, potential_savings = _run_diagnostics(
        turns=turns,
        tools=tools,
        primary_model=primary_model,
        is_static_mcp=is_static_mcp,
        cumulative_input_tokens=cumulative_in,
        cumulative_cached_tokens=cumulative_cached,
    )

    savings_pct = (
        round((potential_savings / cumulative_in) * 100, 1) if cumulative_in > 0 else 0.0
    )
    cost_savings = round(
        max(
            estimate_input_savings_usd(primary_model, potential_savings),
            sum(f.estimated_cost_savings_usd for f in findings if f.code == "UNCACHED_MULTI_TURN_PREFIX")
            + estimate_input_savings_usd(primary_model, potential_savings),
        ),
        6,
    )
    health_score = _compute_health_score(findings, savings_pct, peak_turn.utilization_pct)

    return SessionProfile(
        source_name=source_name,
        provider=primary_provider,
        primary_model=primary_model,
        context_window_limit=spec.context_window,
        turn_count=len(turns),
        peak_input_tokens=peak_turn.input_tokens,
        peak_utilization_pct=peak_turn.utilization_pct,
        cumulative_input_tokens=cumulative_in,
        cumulative_output_tokens=cumulative_out,
        cumulative_cached_tokens=cumulative_cached,
        total_estimated_cost_usd=total_cost,
        potential_token_savings=potential_savings,
        potential_savings_pct=savings_pct,
        potential_cost_savings_usd=cost_savings,
        health_score=health_score,
        category_totals=dict(
            sorted(category_totals.items(), key=lambda kv: kv[1], reverse=True)
        ),
        peak_turn_categories=dict(
            sorted(peak_turn.category_tokens.items(), key=lambda kv: kv[1], reverse=True)
        ),
        turns=turns,
        tools=tools,
        findings=findings,
    )


def analyze_text(
    raw_text: str,
    *,
    source_name: str = "inline",
    model_override: str | None = None,
) -> SessionProfile:
    """Parse and profile a JSON or JSONL string in one call."""
    records = parse_trace_text(raw_text, default_model=model_override)
    return analyze_records(records, source_name=source_name, model_override=model_override)


def analyze_file(
    path: str | Path,
    *,
    model_override: str | None = None,
) -> SessionProfile:
    """Parse and profile a JSON or JSONL file from disk."""
    file_path = Path(path)
    records = parse_trace_file(file_path, default_model=model_override)
    return analyze_records(
        records, source_name=file_path.name, model_override=model_override
    )
