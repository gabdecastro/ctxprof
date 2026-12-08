"""Command-line interface for ctxprof."""

from __future__ import annotations

import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ctxprof import __version__
from ctxprof.analyzer import analyze_file, analyze_text
from ctxprof.exporters import render_json, render_markdown, render_terminal
from ctxprof.models import SessionProfile, Severity
from ctxprof.proxy import create_proxy_app

app = typer.Typer(
    name="ctxprof",
    help="Local-first Context Window Profiler & Token Debugger for LLMs, Agents, and MCP.",
    no_args_is_help=True,
    add_completion=False,
)

console = Console()
err_console = Console(stderr=True)


class OutputFormat(StrEnum):
    TERMINAL = "terminal"
    JSON = "json"
    MARKDOWN = "markdown"
    HTML = "html"


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"ctxprof {__version__}")
        raise typer.Exit(0)


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-V",
            help="Show ctxprof version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = None,
) -> None:
    """Context Window Profiler & Token Debugger."""


def _load_profile(target: str, model: str | None) -> SessionProfile:
    if target == "-":
        raw = sys.stdin.read()
        return analyze_text(raw, source_name="stdin", model_override=model)
    path = Path(target)
    if not path.exists():
        err_console.print(f"[bold red]Error:[/bold red] File not found: {path}")
        raise typer.Exit(2)
    return analyze_file(path, model_override=model)


def _evaluate_budget_gates(
    profile: SessionProfile,
    *,
    max_peak_tokens: int | None,
    max_waste_pct: float | None,
    min_score: int | None,
    fail_on_critical: bool,
) -> list[str]:
    violations: list[str] = []
    if max_peak_tokens is not None and profile.peak_input_tokens > max_peak_tokens:
        violations.append(
            f"Peak input tokens ({profile.peak_input_tokens:,}) exceeded budget ({max_peak_tokens:,})."
        )
    if max_waste_pct is not None and profile.potential_savings_pct > max_waste_pct:
        violations.append(
            f"Estimated token waste ({profile.potential_savings_pct:.1f}%) exceeded threshold ({max_waste_pct:.1f}%)."
        )
    if min_score is not None and profile.health_score < min_score:
        violations.append(
            f"Efficiency score ({profile.health_score}/100) is below minimum ({min_score}/100)."
        )
    if fail_on_critical:
        crits = [f for f in profile.findings if f.severity == Severity.CRITICAL]
        if crits:
            violations.append(
                f"{len(crits)} CRITICAL finding(s) detected: {', '.join(c.code for c in crits)}."
            )
    return violations


@app.command()
def analyze(
    target: Annotated[
        str,
        typer.Argument(help="Path to JSON/JSONL payload or trace file (use '-' for stdin)."),
    ],
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override target model for window and cost calculation."),
    ] = None,
    fmt: Annotated[
        OutputFormat,
        typer.Option("--format", "-f", help="Output format."),
    ] = OutputFormat.TERMINAL,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write report output to file."),
    ] = None,
    max_peak_tokens: Annotated[
        int | None,
        typer.Option("--max-peak-tokens", help="CI gate: fail if peak turn exceeds token budget."),
    ] = None,
    max_waste_pct: Annotated[
        float | None,
        typer.Option("--max-waste-pct", help="CI gate: fail if waste % exceeds threshold."),
    ] = None,
    min_score: Annotated[
        int | None,
        typer.Option("--min-score", help="CI gate: fail if efficiency score is below threshold."),
    ] = None,
    fail_on_critical: Annotated[
        bool,
        typer.Option("--fail-on-critical", help="CI gate: fail if any CRITICAL finding exists."),
    ] = False,
) -> None:
    """Profile an LLM payload, multi-turn JSONL agent trace, or MCP manifest."""
    try:
        profile = _load_profile(target, model)
    except (ValueError, TypeError) as exc:
        err_console.print(f"[bold red]Parse Error:[/bold red] {exc}")
        raise typer.Exit(2) from None

    rendered: str | None = None
    if fmt == OutputFormat.JSON:
        rendered = render_json(profile)
    elif fmt == OutputFormat.MARKDOWN:
        rendered = render_markdown(profile)
    elif fmt == OutputFormat.HTML:
        from ctxprof.ui import render_standalone_html

        rendered = render_standalone_html(profile)

    if out is not None:
        if rendered is None:
            rendered = render_markdown(profile)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        console.print(f"[green]✓ Wrote {fmt.value} report to[/green] {out}")
    elif rendered is not None:
        sys.stdout.write(rendered)
    else:
        render_terminal(profile, console=console)

    violations = _evaluate_budget_gates(
        profile,
        max_peak_tokens=max_peak_tokens,
        max_waste_pct=max_waste_pct,
        min_score=min_score,
        fail_on_critical=fail_on_critical,
    )
    if violations:
        err_console.print("\n[bold red]✗ CI Context Budget Gate Failed:[/bold red]")
        for v in violations:
            err_console.print(f"  • {v}")
        raise typer.Exit(1)


@app.command("audit-mcp")
def audit_mcp(
    target: Annotated[
        str,
        typer.Argument(help="Path to MCP tools/list JSON file (or '-' for stdin)."),
    ],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Reference LLM for token & 10-turn cost projection."),
    ] = "claude-sonnet-4",
    max_tool_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tool-tokens",
            help="CI gate: fail if any single MCP tool schema exceeds this token limit.",
        ),
    ] = None,
    max_total_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-total-tokens",
            help="CI gate: fail if combined MCP manifest exceeds this token limit.",
        ),
    ] = None,
) -> None:
    """Audit an MCP server's tool definitions for token bloat and multi-turn tax."""
    profile = _load_profile(target, model)
    total_schema_tok = profile.peak_input_tokens
    ten_turn_cost = profile.total_estimated_cost_usd * 10

    console.print()
    console.print(
        Panel(
            f"[bold]Source:[/bold] {profile.source_name}   "
            f"[bold]Tools:[/bold] {len(profile.tools)}   "
            f"[bold]Per-Turn Tax:[/bold] [magenta]{total_schema_tok:,} tok[/magenta]   "
            f"[bold]10-Turn Overhead ({model}):[/bold] {total_schema_tok * 10:,} tok (~${ten_turn_cost:.4f})",
            title="[bold]ctxprof — MCP Server Token Audit[/bold]",
            border_style="magenta",
        )
    )

    tbl = Table(box=box.SIMPLE_HEAVY, header_style="bold")
    tbl.add_column("#", justify="right")
    tbl.add_column("MCP Tool")
    tbl.add_column("Schema Tokens", justify="right")
    tbl.add_column("Share", justify="right")
    tbl.add_column("Params", justify="right")
    tbl.add_column("Desc Chars", justify="right")
    tbl.add_column("Assessment")

    sorted_tools = sorted(profile.tools, key=lambda t: t.schema_tokens, reverse=True)
    for idx, tf in enumerate(sorted_tools, start=1):
        share = (tf.schema_tokens / max(1, total_schema_tok)) * 100
        if tf.schema_tokens >= 700:
            badge = "[bold red]CRITICAL BLOAT[/bold red]"
        elif tf.schema_tokens >= 350:
            badge = "[bold yellow]VERBOSE[/bold yellow]"
        else:
            badge = "[green]LEAN[/green]"
        tbl.add_row(
            str(idx),
            tf.name,
            f"{tf.schema_tokens:,}",
            f"{share:.1f}%",
            str(tf.parameter_count),
            f"{tf.description_length:,}",
            badge,
        )
    console.print(tbl)

    failures: list[str] = []
    if max_total_tokens is not None and total_schema_tok > max_total_tokens:
        failures.append(
            f"Total MCP schema footprint ({total_schema_tok:,} tok) > budget ({max_total_tokens:,} tok)."
        )
    if max_tool_tokens is not None:
        offenders = [t for t in sorted_tools if t.schema_tokens > max_tool_tokens]
        if offenders:
            names = ", ".join(f"{t.name} ({t.schema_tokens} tok)" for t in offenders)
            failures.append(f"Tools exceeding {max_tool_tokens} tok/tool limit: {names}")

    if failures:
        err_console.print("\n[bold red]✗ MCP Token Budget Gate Failed:[/bold red]")
        for item in failures:
            err_console.print(f"  • {item}")
        raise typer.Exit(1)


@app.command()
def export(
    target: Annotated[
        str,
        typer.Argument(help="Path to JSON/JSONL trace file."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Destination file (.html, .md, or .json)."),
    ],
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override target model."),
    ] = None,
) -> None:
    """Export a trace profile to a standalone HTML flamegraph report, Markdown, or JSON."""
    profile = _load_profile(target, model)
    suffix = out.suffix.lower()
    if suffix in (".md", ".markdown"):
        content = render_markdown(profile)
    elif suffix == ".json":
        content = render_json(profile)
    else:
        from ctxprof.ui import render_standalone_html

        content = render_standalone_html(profile)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    console.print(f"[bold green]✓ Exported report:[/bold green] {out}")


@app.command()
def proxy(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Bind port.")] = 8787,
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="JSONL file to append captured turns."),
    ] = Path("ctxprof.capture.jsonl"),
) -> None:
    """Run a transparent local HTTP/SSE proxy that captures LLM traffic live."""
    base = f"http://{host}:{port}"
    console.print(
        Panel(
            f"[bold green]Listening on:[/bold green] {base}\n"
            f"[bold]Recording to:[/bold] {out}\n\n"
            "[bold]Point your SDKs / Agents without code changes:[/bold]\n"
            f"  export OPENAI_BASE_URL={base}/openai/v1\n"
            f"  export ANTHROPIC_BASE_URL={base}/anthropic\n"
            f"  export GEMINI_BASE_URL={base}/gemini\n\n"
            f"[dim]Live JSON profile endpoint: {base}/_ctxprof/profile[/dim]",
            title="[bold]ctxprof Live Capture Proxy[/bold]",
            border_style="green",
        )
    )
    proxy_app, _ = create_proxy_app(output_path=out)
    uvicorn.run(proxy_app, host=host, port=port, log_level="info")


@app.command()
def ui(
    target: Annotated[
        Path | None,
        typer.Argument(help="Optional JSON/JSONL file to preload in the dashboard."),
    ] = None,
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Bind port.")] = 8788,
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Automatically open browser."),
    ] = False,
) -> None:
    """Launch the interactive local Context Window Debugger Web UI."""
    from ctxprof.ui import create_ui_app

    if target is not None and not target.exists():
        err_console.print(f"[bold red]Error:[/bold red] File not found: {target}")
        raise typer.Exit(2)

    url = f"http://{host}:{port}"
    console.print(
        Panel(
            f"[bold cyan]Dashboard URL:[/bold cyan] {url}\n"
            f"[bold]Preloaded trace:[/bold] {target if target else '(none — drop any .json/.jsonl in UI)'}",
            title="[bold]ctxprof Interactive Web Debugger[/bold]",
            border_style="cyan",
        )
    )
    if open_browser:
        import webbrowser

        webbrowser.open(url)

    ui_app = create_ui_app(initial_file=target)
    uvicorn.run(ui_app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
