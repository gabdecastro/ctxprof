# `ctxprof` — Context Window Profiler & Token Debugger

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)

**`ctxprof`** is a **local-first Context Window Profiler & Token Debugger** for LLMs, multi-turn AI Agents, and **MCP (Model Context Protocol)** servers.

No SaaS signup, no external telemetry, and zero SDK lock-in — inspect exactly where your tokens and dollars go turn-by-turn across **OpenAI** (Chat & Responses), **Anthropic Claude**, **Google Gemini**, and **MCP `tools/list` manifests**.

---

## Why `ctxprof`?

Modern AI agents rarely fail because of a 50-token system prompt. They degrade and burn budget silently due to:

1. **MCP & Tool-Schema Bloat:** 25+ connected MCP tools injecting 6,000+ schema tokens on *every single turn* when only 1 tool is ever called.
2. **Echoed Tool-Output Dumps:** A single unpaginated file read or SQL result in Turn 1 getting re-billed across Turns 2..10.
3. **Duplicate Context & Broken Prefix Caching:** Repeated RAG chunks or mutated system prefixes invalidating 75–90% prompt-cache discounts.

`ctxprof` makes those invisible costs visible in seconds — in your terminal, in an interactive local Flamegraph Web UI, or as a deterministic CI budget gate on Pull Requests.

---

## Quickstart

Run directly with [`uv`](https://docs.astral.sh/uv/) or install via `pip`:

```bash
# Clone & install locally
git clone https://github.com/your-username/ctxprof.git
cd ctxprof
uv sync

# 1. Profile a multi-turn agent trace
uv run ctxprof analyze examples/bloated_coding_agent.jsonl

# 2. Audit an MCP server's tool definitions for per-turn token tax
uv run ctxprof audit-mcp examples/mcp_enterprise_server.json

# 3. Launch the interactive local Web Flamegraph Debugger
uv run ctxprof ui examples/bloated_coding_agent.jsonl --open

# 4. Export a zero-dependency standalone HTML report (for CI artifacts or sharing)
uv run ctxprof export examples/bloated_coding_agent.jsonl -o report.html
```

---

## Example Output

```text
╭────────────────────── ctxprof — Context Window Profile ──────────────────────╮
│  Source:          bloated_coding_agent.jsonl (OPENAI)   Score:  19/100       │
│  Model:           gpt-4o (128,000 window)               Peak:   6,208 (4.8%) │
│  Turns Profiled:  3                                     Input:  13,786 tok   │
│  Est. Cost:       $0.03535                              Waste:  10,443 (75.8%)│
╰──────────────────────────────────────────────────────────────────────────────╯

  Category         Tokens   Share   Distribution
 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Tool Outputs      9,464   68.6%   ████████████████░░░░░░░░
  Tool Schemas      4,089   29.7%   ███████░░░░░░░░░░░░░░░░░
  Tool Calls          104    0.8%   ░░░░░░░░░░░░░░░░░░░░░░░░
  System Prompt        63    0.5%   ░░░░░░░░░░░░░░░░░░░░░░░░

Diagnostics & Optimization Opportunities
  [CRIT] Large output from `read_repo_file` (4,732 tok) (save ~6,624 tok)
  [CRIT] 2 tool schema(s) exceed lean token budget (save ~2,739 tok)
  [WARN] 2 defined tool(s) were never invoked (save ~3,819 tok)
  [INFO] Zero prompt-cache hits across 3-turn trajectory
```

---

## Zero-Code Live Capture Proxy (HTTP + Streaming SSE)

Don't have `.jsonl` request logs yet? Start the transparent local capture proxy and point any SDK or coding agent at it — **SSE streaming is forwarded chunk-by-chunk with zero buffering**:

```bash
ctxprof proxy --port 8787 --out live-agent.jsonl
```

Point your environment variables at the proxy:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8787/openai/v1
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787/anthropic
export GEMINI_BASE_URL=http://127.0.0.1:8787/gemini
```

Then inspect the captured session at any time:

```bash
ctxprof ui live-agent.jsonl
```

---

## CI/CD Context Budget Gates

Prevent bloated MCP schemas or prompt regressions from merging into `main`:

```bash
# Fail CI if waste exceeds 25%, Efficiency Score < 70, or any CRITICAL anti-pattern appears
ctxprof analyze trace.jsonl \
  --max-waste-pct 25 \
  --min-score 70 \
  --fail-on-critical \
  --format markdown \
  --out pr-context-report.md

# Enforce strict token budgets on your MCP server's tools/list manifest
ctxprof audit-mcp mcp-tools.json --max-tool-tokens 350 --max-total-tokens 2500
```

---

## Architecture

```mermaid
flowchart LR
  A["Payloads / JSONL / stdin"] --> P["Multi-Provider Parsers\n(OpenAI, Anthropic, Gemini, MCP)"]
  L["Live SDK Traffic\n(HTTP + SSE Proxy)"] --> P
  P --> T["Normalized TurnRecords\n+ tiktoken BPE Counter"]
  T --> E["Diagnostics Engine\n& Pricing Registry"]
  E --> R1["Rich Terminal CLI\n& CI Budget Gates"]
  E --> R2["Interactive Web UI\n& Standalone HTML"]
  E --> R3["Markdown / JSON\nPR Reports"]
```

### Automated Diagnostic Detectors

| Rule Code | What It Detects |
| :--- | :--- |
| `UNUSED_TOOL_SCHEMAS` | Tools injected across turns that are never invoked once (deduplicated across history). |
| `VERBOSE_TOOL_SCHEMA` | Individual tool definitions exceeding lean token budgets (`>= 350` warn / `>= 700` crit). |
| `OVERSIZED_TOOL_OUTPUT` | Huge tool responses (`>= 1,200` tok) and their multi-turn echo amplification. |
| `DUPLICATE_CONTEXT` | Identical content blocks repeated inside the same turn (duplicate file reads / RAG chunks). |
| `UNCACHED_MULTI_TURN_PREFIX` | Multi-turn trajectories re-billing identical prefixes with zero prompt-cache hits. |
| `CONTEXT_SATURATION_RISK` | Context window entering quality degradation (`>= 60%`) or truncation risk (`>= 85%`). |

---

## Python API

You can also embed `ctxprof` directly inside your Python eval suites:

```python
from ctxprof.analyzer import analyze_file

profile = analyze_file("examples/bloated_coding_agent.jsonl")
print(f"Score: {profile.health_score}/100 | Waste: {profile.potential_savings_pct}%")
for finding in profile.findings:
    print(finding.severity, finding.code, finding.estimated_token_savings)
```

---

## License

MIT © Gabriel Castro
