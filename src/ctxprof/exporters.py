"""Terminal (Rich), Markdown, and JSON report exporters for SessionProfile."""

from __future__ import annotations

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ctxprof.models import CATEGORY_LABELS, SegmentCategory, SessionProfile, Severity

CATEGORY_COLORS: dict[str, str] = {
    SegmentCategory.SYSTEM_PROMPT.value: "cyan",
    SegmentCategory.TOOL_SCHEMA.value: "magenta",
    SegmentCategory.USER_MESSAGE.value: "green",
    SegmentCategory.ASSISTANT_MESSAGE.value: "blue",
    SegmentCategory.REASONING.value: "bright_magenta",
    SegmentCategory.TOOL_CALL.value: "yellow",
    SegmentCategory.TOOL_OUTPUT.value: "dark_orange",
    SegmentCategory.MEDIA_ATTACHMENT.value: "bright_cyan",
}

SEVERITY_STYLES: dict[Severity, tuple[str, str]] = {
    Severity.CRITICAL: ("bold red", "CRIT"),
    Severity.WARNING: ("bold yellow", "WARN"),
    Severity.INFO: ("bold cyan", "INFO"),
}


def _health_color(score: int) -> str:
    if score >= 80:
        return "bold green"
    if score >= 55:
        return "bold yellow"
    return "bold red"


def _bar(ratio: float, width: int = 22, color: str = "cyan") -> Text:
    clamped = max(0.0, min(1.0, ratio))
    filled = round(clamped * width)
    txt = Text()
    txt.append("█" * filled, style=color)
    txt.append("░" * (width - filled), style="bright_black")
    return txt


def render_terminal(
    profile: SessionProfile,
    *,
    console: Console | None = None,
    max_tools: int = 12,
) -> None:
    """Render an interactive-grade Rich profiling report to the terminal."""
    out = console or Console()
    score_style = _health_color(profile.health_score)

    summary = Table.grid(padding=(0, 3))
    summary.add_column(style="bold")
    summary.add_column()
    summary.add_column(style="bold")
    summary.add_column()

    summary.add_row(
        "Source:",
        f"{profile.source_name} ({profile.provider.value.upper()})",
        "Efficiency Score:",
        Text(f"{profile.health_score}/100", style=score_style),
    )
    summary.add_row(
        "Model:",
        f"{profile.primary_model} ({profile.context_window_limit:,} window)",
        "Peak Context:",
        f"{profile.peak_input_tokens:,} tok ({profile.peak_utilization_pct:.1f}%)",
    )
    summary.add_row(
        "Turns Profiled:",
        str(profile.turn_count),
        "Cumulative Input:",
        f"{profile.cumulative_input_tokens:,} tok (+{profile.cumulative_output_tokens:,} out)",
    )
    summary.add_row(
        "Est. Cost:",
        f"${profile.total_estimated_cost_usd:.5f}",
        "Potential Savings:",
        Text(
            f"{profile.potential_token_savings:,} tok ({profile.potential_savings_pct:.1f}%) "
            f"~ ${profile.potential_cost_savings_usd:.5f}",
            style="bold green" if profile.potential_token_savings > 0 else "dim",
        ),
    )

    out.print()
    out.print(
        Panel(
            summary,
            title="[bold]ctxprof — Context Window Profile[/bold]",
            border_style="bright_blue",
            padding=(1, 2),
        )
    )

    # Category Distribution Table
    cat_table = Table(
        title="Context Token Distribution (Cumulative)",
        box=box.SIMPLE_HEAVY,
        header_style="bold",
    )
    cat_table.add_column("Category")
    cat_table.add_column("Tokens", justify="right")
    cat_table.add_column("Share", justify="right")
    cat_table.add_column("Distribution")

    total_in = max(1, profile.cumulative_input_tokens)
    for cat_key, tok in profile.category_totals.items():
        try:
            label = CATEGORY_LABELS[SegmentCategory(cat_key)]
        except ValueError:
            label = cat_key
        share = tok / total_in
        color = CATEGORY_COLORS.get(cat_key, "cyan")
        cat_table.add_row(
            Text(label, style=color),
            f"{tok:,}",
            f"{share * 100:.1f}%",
            _bar(share, width=24, color=color),
        )
    out.print(cat_table)

    # Turn-by-Turn Trajectory Table (when multi-turn)
    if len(profile.turns) > 1:
        turn_table = Table(
            title="Turn-by-Turn Context Trajectory",
            box=box.SIMPLE_HEAVY,
            header_style="bold",
        )
        turn_table.add_column("Turn", justify="right")
        turn_table.add_column("Input Tok", justify="right")
        turn_table.add_column("Δ Growth", justify="right")
        turn_table.add_column("Window %", justify="right")
        turn_table.add_column("Tool Schemas", justify="right")
        turn_table.add_column("Tool Outputs", justify="right")
        turn_table.add_column("Est. Cost", justify="right")

        for t in profile.turns:
            delta_str = (
                f"+{t.delta_input_tokens:,}"
                if t.delta_input_tokens >= 0
                else f"{t.delta_input_tokens:,}"
            )
            schema_tok = t.category_tokens.get(SegmentCategory.TOOL_SCHEMA.value, 0)
            tool_out_tok = t.category_tokens.get(SegmentCategory.TOOL_OUTPUT.value, 0)
            turn_table.add_row(
                f"#{t.turn_index}",
                f"{t.input_tokens:,}",
                delta_str,
                f"{t.utilization_pct:.1f}%",
                f"{schema_tok:,}",
                f"{tool_out_tok:,}",
                f"${t.estimated_cost_usd:.5f}",
            )
        out.print(turn_table)

    # Tool Footprint Audit Table
    if profile.tools:
        tool_table = Table(
            title=f"Top Tool Footprints (showing min({max_tools}, {len(profile.tools)}))",
            box=box.SIMPLE_HEAVY,
            header_style="bold",
        )
        tool_table.add_column("Tool Name")
        tool_table.add_column("Schema / Turn", justify="right")
        tool_table.add_column("Cumulative Schema", justify="right")
        tool_table.add_column("Calls", justify="right")
        tool_table.add_column("Output Tok", justify="right")
        tool_table.add_column("Status")

        for tf in profile.tools[:max_tools]:
            if tf.unused:
                status = Text("UNUSED", style="bold yellow")
            elif tf.schema_tokens >= 350:
                status = Text("BLOATED SCHEMA", style="bold magenta")
            else:
                status = Text("ACTIVE", style="green")
            tool_table.add_row(
                tf.name,
                f"{tf.schema_tokens:,}",
                f"{tf.cumulative_schema_tokens:,}",
                str(tf.call_count),
                f"{tf.output_tokens_total:,}",
                status,
            )
        out.print(tool_table)

    # Diagnostics & Recommendations
    if profile.findings:
        out.print("\n[bold]Diagnostics & Optimization Opportunities[/bold]")
        for f in profile.findings:
            style, badge = SEVERITY_STYLES[f.severity]
            savings_note = (
                f" [green](save ~{f.estimated_token_savings:,} tok / "
                f"${f.estimated_cost_savings_usd:.5f})[/green]"
                if f.estimated_token_savings > 0 or f.estimated_cost_savings_usd > 0
                else ""
            )
            out.print(f"  [{style}][{badge}][/{style}] [bold]{f.title}[/bold]{savings_note}")
            out.print(f"        {f.description}")
            out.print(f"        [dim]Fix:[/dim] {f.recommendation}\n")
    else:
        out.print("\n[bold green]✓ No significant context waste anti-patterns detected.[/bold green]\n")


def render_markdown(profile: SessionProfile) -> str:
    """Render a clean GitHub-Flavored Markdown report suitable for PR comments and docs."""
    lines: list[str] = [
        f"## `ctxprof` Context Window Report — `{profile.source_name}`",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Efficiency Score** | **{profile.health_score} / 100** |",
        f"| **Provider / Model** | `{profile.provider.value}` / `{profile.primary_model}` |",
        f"| **Turns Profiled** | {profile.turn_count} |",
        f"| **Peak Context Window** | {profile.peak_input_tokens:,} / {profile.context_window_limit:,} tok ({profile.peak_utilization_pct:.1f}%) |",
        f"| **Cumulative Input Tokens** | {profile.cumulative_input_tokens:,} tok |",
        f"| **Estimated Total Cost** | ${profile.total_estimated_cost_usd:.5f} |",
        f"| **Potential Savings** | **{profile.potential_token_savings:,} tok ({profile.potential_savings_pct:.1f}%)** (~${profile.potential_cost_savings_usd:.5f}) |",
        "",
        "### Token Distribution by Category",
        "",
        "| Category | Cumulative Tokens | Share |",
        "| :--- | ---: | ---: |",
    ]

    total_in = max(1, profile.cumulative_input_tokens)
    for cat_key, tok in profile.category_totals.items():
        try:
            label = CATEGORY_LABELS[SegmentCategory(cat_key)]
        except ValueError:
            label = cat_key
        lines.append(f"| {label} | {tok:,} | {(tok / total_in) * 100:.1f}% |")

    if profile.tools:
        lines.extend(
            [
                "",
                "### Top Tool Footprints",
                "",
                "| Tool | Schema / Turn | Cumulative Schema | Calls | Output Tokens | Status |",
                "| :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for tf in profile.tools[:15]:
            status = "Unused" if tf.unused else ("Bloated" if tf.schema_tokens >= 350 else "Active")
            lines.append(
                f"| `{tf.name}` | {tf.schema_tokens:,} | {tf.cumulative_schema_tokens:,} | "
                f"{tf.call_count} | {tf.output_tokens_total:,} | {status} |"
            )

    if profile.findings:
        lines.extend(["", "### Diagnostics & Recommendations", ""])
        for f in profile.findings:
            badge = f.severity.value.upper()
            sav = (
                f" *(est. savings: {f.estimated_token_savings:,} tok)*"
                if f.estimated_token_savings > 0
                else ""
            )
            lines.append(f"- **[{badge}] {f.title}**{sav}")
            lines.append(f"  - {f.description}")
            lines.append(f"  - *Recommendation:* {f.recommendation}")

    return "\n".join(lines) + "\n"


def render_json(profile: SessionProfile) -> str:
    """Serialize SessionProfile to pretty-printed JSON."""
    return profile.model_dump_json(indent=2)
