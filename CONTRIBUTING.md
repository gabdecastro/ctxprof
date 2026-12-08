# Contributing to `ctxprof`

Thank you for helping improve developer tooling for AI Engineers!

## Local Development Setup

`ctxprof` uses [`uv`](https://docs.astral.sh/uv/) for fast, reproducible Python dependency management:

```bash
git clone https://github.com/your-username/ctxprof.git
cd ctxprof
uv sync --extra dev
```

## Running Checks

Before opening a Pull Request, run linting and tests:

```bash
uv run ruff check src/ tests/
uv run pytest -v
```

## Adding a New Provider Parser or Diagnostic Rule

1. **Provider Parsers** live in `src/ctxprof/parsers.py` and normalize payloads into `TurnRecord` and `ContextSegment` models (`src/ctxprof/models.py`).
2. **Diagnostic Detectors** live in `src/ctxprof/analyzer.py` and emit `DiagnosticFinding` entries with non-overlapping `estimated_token_savings`.
3. **Model Specs & Pricing** live in `src/ctxprof/pricing.py`.
4. Add unit tests covering representative payloads in `tests/`.
