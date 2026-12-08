"""CLI and CI budget-gate integration tests."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from ctxprof.cli import app

runner = CliRunner()
EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_cli_version() -> None:
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0
    assert "ctxprof" in res.stdout


def test_cli_analyze_lean_passes_budget_gates() -> None:
    lean = EXAMPLES_DIR / "lean_anthropic_session.json"
    res = runner.invoke(
        app,
        [
            "analyze",
            str(lean),
            "--max-peak-tokens",
            "5000",
            "--min-score",
            "80",
            "--fail-on-critical",
        ],
    )
    assert res.exit_code == 0


def test_cli_analyze_bloated_fails_ci_budget_gate() -> None:
    bloated = EXAMPLES_DIR / "bloated_coding_agent.jsonl"
    res = runner.invoke(
        app,
        [
            "analyze",
            str(bloated),
            "--max-waste-pct",
            "20",
            "--fail-on-critical",
        ],
    )
    assert res.exit_code == 1


def test_cli_audit_mcp_budget_gate() -> None:
    mcp_file = EXAMPLES_DIR / "mcp_enterprise_server.json"
    ok = runner.invoke(app, ["audit-mcp", str(mcp_file), "--max-total-tokens", "5000"])
    assert ok.exit_code == 0

    fail = runner.invoke(app, ["audit-mcp", str(mcp_file), "--max-tool-tokens", "250"])
    assert fail.exit_code == 1


def test_cli_export_html_markdown_and_json(tmp_path: Path) -> None:
    bloated = EXAMPLES_DIR / "bloated_coding_agent.jsonl"
    out_html = tmp_path / "report.html"
    out_md = tmp_path / "report.md"
    out_json = tmp_path / "report.json"

    for dest in (out_html, out_md, out_json):
        res = runner.invoke(app, ["export", str(bloated), "-o", str(dest)])
        assert res.exit_code == 0
        assert dest.exists()
        assert dest.stat().st_size > 100
