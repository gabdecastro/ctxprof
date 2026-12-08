"""Interactive local Web Dashboard (FastAPI) and standalone HTML report renderer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from ctxprof.analyzer import analyze_file, analyze_text
from ctxprof.models import SessionProfile


class AnalyzeRequest(BaseModel):
    """Request payload for in-browser trace analysis."""

    raw_text: str
    source_name: str = "uploaded-trace.jsonl"
    model: str | None = None


def _build_demo_trace_json() -> str:
    """Create a realistic 3-turn agent trace demonstrating MCP bloat and oversized outputs."""
    bloated_desc = (
        "Enterprise cloud resource query tool. Supports filtering across clusters, namespaces, "
        "labels, annotations, owner references, custom resource definitions, pod metrics, "
        "replica sets, ingress controllers, persistent volume claims, and historical audit events. "
        * 4
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_repo_file",
                "description": "Read a UTF-8 file from the repository.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp_k8s_omniscient_inspector",
                "description": bloated_desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        f"filter_dimension_{i}": {
                            "type": "string",
                            "description": f"Optional filter predicate #{i} for deep cluster traversal.",
                        }
                        for i in range(1, 16)
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp_jira_bulk_epic_migrator",
                "description": bloated_desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        f"jira_field_{i}": {
                            "type": "string",
                            "description": f"Custom enterprise Jira schema attribute #{i}.",
                        }
                        for i in range(1, 12)
                    },
                },
            },
        },
    ]

    sys_msg = {
        "role": "system",
        "content": (
            "You are a senior reliability engineering agent. Diagnose root causes accurately "
            "and cite specific configuration lines."
        ),
    }
    user_msg = {"role": "user", "content": "Why is the checkout worker timing out on startup?"}
    call_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_01",
                "type": "function",
                "function": {
                    "name": "read_repo_file",
                    "arguments": '{"path":"services/checkout/config.yaml"}',
                },
            }
        ],
    }
    huge_dump = "\n".join(
        f"2026-12-08T10:00:{i % 60:02d}Z DEBUG [env_dump_{i}] REDIS_POOL_IDLE_ENTRY={i} "
        "CONNECTION_BACKOFF_MS=30000 HEALTHCHECK_PROBE_VERBOSE_PAYLOAD=true"
        for i in range(110)
    )
    tool_out = {
        "role": "tool",
        "tool_call_id": "call_01",
        "name": "read_repo_file",
        "content": huge_dump,
    }

    turns = [
        {
            "model": "gpt-4o",
            "tools": tools,
            "messages": [sys_msg, user_msg],
            "response": {"choices": [{"message": call_msg}]},
        },
        {
            "model": "gpt-4o",
            "tools": tools,
            "messages": [sys_msg, user_msg, call_msg, tool_out],
            "response": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "CONNECTION_BACKOFF_MS is set to 30000ms per retry.",
                        }
                    }
                ]
            },
        },
        {
            "model": "gpt-4o",
            "tools": tools,
            "messages": [
                sys_msg,
                user_msg,
                call_msg,
                tool_out,
                {
                    "role": "assistant",
                    "content": "CONNECTION_BACKOFF_MS is set to 30000ms per retry.",
                },
                {"role": "user", "content": "Suggest a safe patch value."},
            ],
            "response": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Lower CONNECTION_BACKOFF_MS to 1500ms with max 3 retries.",
                        }
                    }
                ]
            },
        },
    ]
    return "\n".join(json.dumps(t) for t in turns)


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <script>
    try {
      document.querySelector('meta[name="color-scheme"]').content =
        localStorage.getItem("color-scheme") ?? "light dark";
    } catch (_) {}
  </script>
  <title>ctxprof — Context Window Profiler &amp; Token Debugger</title>
  <style>
    :root {
      --bg-light: #f6f8fb;
      --bg-dark: #0d1117;
      --surface-light: #ffffff;
      --surface-dark: #161b22;
      --surface-alt-light: #eef2f7;
      --surface-alt-dark: #1f2630;
      --border-light: #d0d7de;
      --border-dark: #30363d;
      --text-light: #1f2328;
      --text-dark: #e6edf3;
      --muted-light: #59636e;
      --muted-dark: #8b949e;
      --brand-light: #0969da;
      --brand-dark: #58a6ff;

      --bg: var(--bg-light);
      --surface: var(--surface-light);
      --surface-alt: var(--surface-alt-light);
      --border: var(--border-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --brand: var(--brand-light);

      @media (prefers-color-scheme: dark) {
        --bg: var(--bg-dark);
        --surface: var(--surface-dark);
        --surface-alt: var(--surface-alt-dark);
        --border: var(--border-dark);
        --text: var(--text-dark);
        --muted: var(--muted-dark);
        --brand: var(--brand-dark);
      }

      @supports (color: light-dark(white, black)) {
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --surface: light-dark(var(--surface-light), var(--surface-dark));
        --surface-alt: light-dark(var(--surface-alt-light), var(--surface-alt-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --brand: light-dark(var(--brand-light), var(--brand-dark));
      }

      --cat-system_prompt: #0ea5e9;
      --cat-tool_schema: #a855f7;
      --cat-user_message: #22c55e;
      --cat-assistant_message: #3b82f6;
      --cat-reasoning: #ec4899;
      --cat-tool_call: #eab308;
      --cat-tool_output: #f97316;
      --cat-media_attachment: #14b8a6;

      color-scheme: light dark;
      accent-color: var(--brand);
    }

    :root:has(> head > meta[name="color-scheme"][content="dark"]) {
      color-scheme: dark;
      --bg: var(--bg-dark);
      --surface: var(--surface-dark);
      --surface-alt: var(--surface-alt-dark);
      --border: var(--border-dark);
      --text: var(--text-dark);
      --muted: var(--muted-dark);
      --brand: var(--brand-dark);
    }

    :root:has(> head > meta[name="color-scheme"][content="light"]) {
      color-scheme: light;
      --bg: var(--bg-light);
      --surface: var(--surface-light);
      --surface-alt: var(--surface-alt-light);
      --border: var(--border-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --brand: var(--brand-light);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }

    code, pre, .mono {
      font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    }

    header.topbar {
      position: sticky;
      inset-block-start: 0;
      z-index: 10;
      background: var(--surface);
      border-block-end: 1px solid var(--border);
      padding: 0.75rem 1.5rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
    }

    .brand-group {
      display: flex;
      align-items: center;
      gap: 0.65rem;
    }

    .brand-badge {
      background: var(--brand);
      color: #fff;
      font-weight: 700;
      font-size: 0.85rem;
      padding: 0.2rem 0.55rem;
      border-radius: 6px;
      letter-spacing: 0.02em;
    }

    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem;
    }

    button, .btn-label {
      cursor: pointer;
      font: inherit;
      font-size: 0.85rem;
      font-weight: 500;
      padding: 0.42rem 0.8rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text);
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
    }

    button:hover, .btn-label:hover {
      border-color: var(--brand);
    }

    button.primary {
      background: var(--brand);
      color: #ffffff;
      border-color: transparent;
    }

    main {
      max-inline-size: 1320px;
      margin-inline: auto;
      padding: 1.25rem 1.5rem 3rem;
      display: grid;
      gap: 1.25rem;
    }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 1rem;
    }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.15rem;
    }

    .kpi-label {
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      font-weight: 600;
    }

    .kpi-value {
      font-size: 1.6rem;
      font-weight: 700;
      margin-block: 0.25rem;
    }

    .kpi-sub {
      font-size: 0.82rem;
      color: var(--muted);
    }

    .score-good { color: #16a34a; }
    .score-warn { color: #d97706; }
    .score-crit { color: #dc2626; }

    h2.section-title {
      font-size: 1rem;
      margin: 0 0 0.85rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
    }

    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      font-size: 0.78rem;
      color: var(--muted);
      margin-block-end: 0.85rem;
    }

    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
    }

    .swatch {
      inline-size: 10px;
      block-size: 10px;
      border-radius: 3px;
      display: inline-block;
    }

    .turn-rows {
      display: grid;
      gap: 0.55rem;
    }

    .turn-row {
      display: grid;
      grid-template-columns: 88px 1fr 130px;
      align-items: center;
      gap: 0.75rem;
      padding: 0.45rem 0.6rem;
      border-radius: 8px;
      border: 1px solid transparent;
      background: transparent;
      inline-size: 100%;
      text-align: start;
    }

    .turn-row[aria-current="true"] {
      border-color: var(--brand);
      background: var(--surface-alt);
    }

    .flamebar-track {
      block-size: 24px;
      background: var(--surface-alt);
      border-radius: 6px;
      overflow: hidden;
      display: flex;
      inline-size: 100%;
    }

    .flamebar-slice {
      block-size: 100%;
      transition: opacity 0.15s ease;
    }

    .flamebar-slice:hover { opacity: 0.82; }

    .segment-flamegraph {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      margin-block-end: 0.9rem;
    }

    .seg-block {
      border: none;
      border-radius: 5px;
      padding: 0.38rem 0.55rem;
      color: #ffffff;
      font-size: 0.76rem;
      font-weight: 600;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      min-inline-size: 68px;
      justify-content: space-between;
    }

    .filter-row {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-block-end: 0.75rem;
    }

    .filter-row input[type="search"], .filter-row select {
      font: inherit;
      font-size: 0.85rem;
      padding: 0.38rem 0.65rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text);
    }

    /* Responsive Accessible Data Table */
    .table-wrapper {
      overflow: auto;
      max-inline-size: 100%;
      max-block-size: min(440px, 70vh);
      container-type: inline-size;
      border: 1px solid var(--border);
      border-radius: 8px;
    }

    table {
      inline-size: 100%;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 0.85rem;
    }

    thead {
      position: sticky;
      inset-block-start: 0;
      z-index: 1;
      background: var(--surface-alt);
    }

    th, td {
      padding: 0.55rem 0.75rem;
      text-align: start;
      border-block-end: 1px solid var(--border);
      white-space: nowrap;
    }

    tbody th {
      position: sticky;
      inset-inline-start: 0;
      background: var(--surface);
      font-weight: 600;
    }

    .num { text-align: end; font-variant-numeric: tabular-nums; }

    @container (width < 600px) {
      table, thead, tbody, tr, th, td { display: block; }
      thead { display: none; }
      tr {
        margin-block-end: 0.75rem;
        border: 1px solid var(--border);
        border-radius: 6px;
      }
      tbody th {
        position: sticky;
        inset-block-start: 0;
        z-index: 2;
        background: var(--surface-alt);
      }
      td { white-space: normal; text-align: start; }
      td.num { text-align: start; }
      table.tools-table {
        --label-2: "Schema / Turn";
        --label-3: "Cumulative";
        --label-4: "Calls";
        --label-5: "Output Tok";
        --label-6: "Status";
      }
      table.tools-table td:nth-child(2)::before { content: var(--label-2) ": "; font-weight: 600; }
      table.tools-table td:nth-child(3)::before { content: var(--label-3) ": "; font-weight: 600; }
      table.tools-table td:nth-child(4)::before { content: var(--label-4) ": "; font-weight: 600; }
      table.tools-table td:nth-child(5)::before { content: var(--label-5) ": "; font-weight: 600; }
      table.tools-table td:nth-child(6)::before { content: var(--label-6) ": "; font-weight: 600; }
    }

    .pill {
      display: inline-block;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 0.15rem 0.48rem;
      border-radius: 999px;
      text-transform: uppercase;
    }

    .pill-unused { background: rgba(234, 179, 8, 0.18); color: #ca8a04; }
    .pill-bloated { background: rgba(168, 85, 247, 0.18); color: #9333ea; }
    .pill-active { background: rgba(34, 197, 94, 0.18); color: #16a34a; }
    .pill-critical { background: rgba(220, 38, 38, 0.18); color: #dc2626; }
    .pill-warning { background: rgba(217, 119, 6, 0.18); color: #d97706; }
    .pill-info { background: rgba(14, 165, 233, 0.18); color: #0284c7; }

    .findings-list {
      display: grid;
      gap: 0.75rem;
    }

    .finding-item {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.85rem 1rem;
      background: var(--surface-alt);
    }

    .finding-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
      margin-block-end: 0.35rem;
    }

    .empty-state {
      text-align: center;
      padding: 3rem 1.5rem;
      border: 2px dashed var(--border);
      border-radius: 12px;
    }

    /* Native Modal Dialog with Scroll Containment */
    dialog {
      max-inline-size: min(860px, 92vw);
      inline-size: 100%;
      max-block-size: 85vh;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: var(--surface);
      color: var(--text);
      padding: 0;
    }

    dialog[open] {
      display: flex;
      flex-direction: column;
    }

    dialog:modal {
      overscroll-behavior: contain;
    }

    dialog::backdrop {
      overflow: hidden;
      overscroll-behavior: contain;
      background-color: rgba(0, 0, 0, 0.55);
      backdrop-filter: blur(2px);
    }

    .dialog-header {
      padding: 0.9rem 1.15rem;
      border-block-end: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
    }

    .dialog-header h1 {
      font-size: 1rem;
      margin: 0;
    }

    .dialog-body {
      padding: 1rem 1.15rem;
      overflow: auto;
    }

    .dialog-body pre {
      margin: 0;
      padding: 0.85rem;
      border-radius: 8px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 0.8rem;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand-group">
      <span class="brand-badge mono">ctxprof</span>
      <strong>Context Window Profiler</strong>
      <span id="source-badge" class="kpi-sub mono"></span>
    </div>
    <div class="toolbar">
      <label class="btn-label" for="trace-file-input">
        Load .json / .jsonl
      </label>
      <input id="trace-file-input" type="file" accept=".json,.jsonl,.txt" hidden>
      <button type="button" id="demo-btn">Load Demo Trace</button>
      <button type="button" id="theme-toggle" aria-label="Toggle color theme">Theme</button>
    </div>
  </header>

  <main id="app-root">
    <section id="empty-view" class="empty-state" hidden>
      <h2>Drop a payload or agent trace to profile its context window</h2>
      <p class="kpi-sub">
        Supports OpenAI (Chat &amp; Responses), Anthropic Messages, Google Gemini, and MCP
        <code>tools/list</code> manifests — 100% local.
      </p>
      <button type="button" class="primary" id="empty-demo-btn">Load Sample Agent Trace</button>
    </section>

    <div id="dashboard-view" hidden style="display: grid; gap: 1.25rem;">
      <section class="kpi-grid" aria-label="Key profiling metrics">
        <div class="card">
          <div class="kpi-label">Efficiency Score</div>
          <div class="kpi-value" id="kpi-score">--</div>
          <div class="kpi-sub" id="kpi-model">--</div>
        </div>
        <div class="card">
          <div class="kpi-label">Peak Context Window</div>
          <div class="kpi-value" id="kpi-peak">--</div>
          <div class="kpi-sub" id="kpi-window">--</div>
        </div>
        <div class="card">
          <div class="kpi-label">Cumulative Tokens &amp; Cost</div>
          <div class="kpi-value" id="kpi-cum">--</div>
          <div class="kpi-sub" id="kpi-cost">--</div>
        </div>
        <div class="card">
          <div class="kpi-label">Estimated Waste / Savings</div>
          <div class="kpi-value score-good" id="kpi-savings">--</div>
          <div class="kpi-sub" id="kpi-savings-usd">--</div>
        </div>
      </section>

      <section class="card">
        <h2 class="section-title">
          <span>Turn-by-Turn Context Flamebars</span>
          <span class="kpi-sub" id="turn-hint">Select a turn to inspect segments</span>
        </h2>
        <div class="legend" id="category-legend"></div>
        <div class="turn-rows" id="turn-rows"></div>
      </section>

      <section class="card">
        <h2 class="section-title">
          <span id="selected-turn-title">Turn #1 Segment Flamegraph</span>
          <span class="kpi-sub mono" id="selected-turn-summary"></span>
        </h2>
        <div class="filter-row">
          <input type="search" id="seg-search" placeholder="Filter segments or tool names..." aria-label="Filter segments">
          <select id="seg-cat-filter" aria-label="Filter by category">
            <option value="all">All Categories</option>
          </select>
        </div>
        <div class="segment-flamegraph" id="segment-flamegraph"></div>
      </section>

      <section class="card" id="findings-card">
        <h2 class="section-title">Diagnostics &amp; Optimization Opportunities</h2>
        <div class="findings-list" id="findings-list"></div>
      </section>

      <section class="card" id="tools-card">
        <h2 class="section-title" id="tools-table-heading">Tool Schema &amp; Output Footprints</h2>
        <div tabindex="0" role="region" aria-labelledby="tools-table-heading" class="table-wrapper">
          <table class="tools-table">
            <thead>
              <tr>
                <th scope="col">Tool Name</th>
                <th scope="col" class="num">Schema / Turn</th>
                <th scope="col" class="num">Cumulative Schema</th>
                <th scope="col" class="num">Calls</th>
                <th scope="col" class="num">Output Tok</th>
                <th scope="col">Status</th>
              </tr>
            </thead>
            <tbody id="tools-tbody"></tbody>
          </table>
        </div>
      </section>
    </div>
  </main>

  <dialog id="segment-dialog" closedby="any" aria-labelledby="dialog-seg-title">
    <div class="dialog-header">
      <h1 id="dialog-seg-title" class="mono">Segment Inspector</h1>
      <div style="display: flex; gap: 0.45rem;">
        <button type="button" id="copy-seg-btn">Copy</button>
        <form method="dialog" style="margin: 0;">
          <button type="submit" autofocus>Close</button>
        </form>
      </div>
    </div>
    <div class="dialog-body">
      <p class="kpi-sub mono" id="dialog-seg-meta" style="margin-block-start: 0;"></p>
      <pre id="dialog-seg-content"></pre>
    </div>
  </dialog>

  <script id="ctxprof-initial-data" type="application/json">__INITIAL_PROFILE_JSON__</script>
  <script id="ctxprof-demo-data" type="application/json">__DEMO_PROFILE_JSON__</script>
  <script>
    const LIVE_API = __LIVE_API_BOOL__;
    const CATEGORIES = {
      system_prompt: ["System Prompt", "#0ea5e9"],
      tool_schema: ["Tool Schemas", "#a855f7"],
      user_message: ["User Messages", "#22c55e"],
      assistant_message: ["Assistant Text", "#3b82f6"],
      reasoning: ["Reasoning", "#ec4899"],
      tool_call: ["Tool Calls", "#eab308"],
      tool_output: ["Tool Outputs", "#f97316"],
      media_attachment: ["Media", "#14b8a6"],
    };

    const fmtInt = (n) => Number(n || 0).toLocaleString("en-US");
    let currentProfile = null;
    let selectedTurnIdx = 0;

    // Populate legend & category dropdown
    const legendEl = document.getElementById("category-legend");
    const catSelect = document.getElementById("seg-cat-filter");
    for (const [key, [label, color]] of Object.entries(CATEGORIES)) {
      const item = document.createElement("span");
      item.className = "legend-item";
      const sw = document.createElement("span");
      sw.className = "swatch";
      sw.style.background = color;
      item.append(sw, document.createTextNode(label));
      legendEl.append(item);

      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = label;
      catSelect.append(opt);
    }

    // Fallback for browsers without native <dialog closedby="any">
    const segDialog = document.getElementById("segment-dialog");
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e, dlg) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOutside = false;
      segDialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e, segDialog); });
      segDialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e, segDialog)) segDialog.close();
      });
    }

    // Two-state system-aware color-scheme toggle
    document.getElementById("theme-toggle").addEventListener("click", () => {
      const meta = document.querySelector('meta[name="color-scheme"]');
      const sysDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
      const sysScheme = sysDark ? "dark" : "light";
      let stored = null;
      try { stored = localStorage.getItem("color-scheme"); } catch (_) {}
      const rendered = (stored === "dark" || stored === "light") ? stored : sysScheme;
      const target = rendered === "dark" ? "light" : "dark";
      if (target === sysScheme) {
        try { localStorage.removeItem("color-scheme"); } catch (_) {}
        meta.content = "light dark";
      } else {
        try { localStorage.setItem("color-scheme", target); } catch (_) {}
        meta.content = target;
      }
    });

    function openSegmentInspector(seg) {
      document.getElementById("dialog-seg-title").textContent = seg.label;
      const catInfo = CATEGORIES[seg.category] || [seg.category, "#64748b"];
      const ratio = seg.tokens > 0 ? (seg.char_count / seg.tokens).toFixed(1) : "0.0";
      document.getElementById("dialog-seg-meta").textContent =
        `Category: ${catInfo[0]}  |  Tokens: ${fmtInt(seg.tokens)}  |  Chars: ${fmtInt(seg.char_count)} (${ratio} chars/tok)`;
      document.getElementById("dialog-seg-content").textContent = seg.content;
      segDialog.showModal();
    }

    document.getElementById("copy-seg-btn").addEventListener("click", async () => {
      const text = document.getElementById("dialog-seg-content").textContent || "";
      try {
        await navigator.clipboard.writeText(text);
      } catch (_) {}
    });

    function renderSelectedTurn() {
      if (!currentProfile || !currentProfile.turns.length) return;
      const turn = currentProfile.turns[selectedTurnIdx] || currentProfile.turns[0];
      document.getElementById("selected-turn-title").textContent =
        `Turn #${turn.turn_index} Segment Flamegraph`;
      document.getElementById("selected-turn-summary").textContent =
        `${fmtInt(turn.input_tokens)} input tok (${turn.utilization_pct}% window) · $${turn.estimated_cost_usd.toFixed(5)}`;

      const query = document.getElementById("seg-search").value.trim().toLowerCase();
      const catFilter = catSelect.value;
      const container = document.getElementById("segment-flamegraph");
      container.replaceChildren();

      const total = Math.max(1, turn.input_tokens);
      const filtered = turn.segments.filter((s) => {
        if (catFilter !== "all" && s.category !== catFilter) return false;
        if (query && !s.label.toLowerCase().includes(query) && !s.content.toLowerCase().includes(query)) {
          return false;
        }
        return true;
      });

      for (const seg of filtered) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "seg-block";
        const color = (CATEGORIES[seg.category] || ["", "#64748b"])[1];
        btn.style.background = color;
        const pct = Math.max(6, Math.min(100, (seg.tokens / total) * 100));
        btn.style.flex = `${pct.toFixed(2)} 1 ${Math.max(90, Math.round(pct * 5))}px`;
        btn.title = `${seg.label} — ${fmtInt(seg.tokens)} tokens (click to inspect)`;
        const nameSpan = document.createElement("span");
        nameSpan.textContent = seg.label;
        nameSpan.style.overflow = "hidden";
        nameSpan.style.textOverflow = "ellipsis";
        const tokSpan = document.createElement("span");
        tokSpan.className = "mono";
        tokSpan.textContent = fmtInt(seg.tokens);
        btn.append(nameSpan, tokSpan);
        btn.addEventListener("click", () => openSegmentInspector(seg));
        container.append(btn);
      }
    }

    function renderProfile(profile) {
      currentProfile = profile;
      const emptyView = document.getElementById("empty-view");
      const dashView = document.getElementById("dashboard-view");
      if (!profile || !profile.turns || !profile.turns.length) {
        emptyView.hidden = false;
        dashView.hidden = true;
        dashView.style.display = "none";
        return;
      }
      emptyView.hidden = true;
      dashView.hidden = false;
      dashView.style.display = "grid";

      document.getElementById("source-badge").textContent =
        `${profile.source_name} · ${profile.provider.toUpperCase()}`;

      const scoreEl = document.getElementById("kpi-score");
      scoreEl.textContent = `${profile.health_score} / 100`;
      scoreEl.className = "kpi-value " + (
        profile.health_score >= 80 ? "score-good" : profile.health_score >= 55 ? "score-warn" : "score-crit"
      );
      document.getElementById("kpi-model").textContent =
        `Model: ${profile.primary_model}`;
      document.getElementById("kpi-peak").textContent =
        `${fmtInt(profile.peak_input_tokens)} tok`;
      document.getElementById("kpi-window").textContent =
        `${profile.peak_utilization_pct}% of ${fmtInt(profile.context_window_limit)} window`;
      document.getElementById("kpi-cum").textContent =
        `${fmtInt(profile.cumulative_input_tokens)} tok`;
      document.getElementById("kpi-cost").textContent =
        `Est. cost: $${profile.total_estimated_cost_usd.toFixed(5)} (${profile.turn_count} turn${profile.turn_count > 1 ? "s" : ""})`;
      document.getElementById("kpi-savings").textContent =
        `${fmtInt(profile.potential_token_savings)} tok (${profile.potential_savings_pct}%)`;
      document.getElementById("kpi-savings-usd").textContent =
        `Potential savings: ~$${profile.potential_cost_savings_usd.toFixed(5)}`;

      // Turn flamebars
      const turnRows = document.getElementById("turn-rows");
      turnRows.replaceChildren();
      const maxTurnTok = Math.max(1, profile.peak_input_tokens);
      selectedTurnIdx = profile.turns.length - 1;

      profile.turns.forEach((t, idx) => {
        const row = document.createElement("button");
        row.type = "button";
        row.className = "turn-row";
        row.setAttribute("aria-current", idx === selectedTurnIdx ? "true" : "false");

        const lbl = document.createElement("span");
        lbl.className = "mono";
        lbl.textContent = `Turn #${t.turn_index}`;

        const track = document.createElement("div");
        track.className = "flamebar-track";
        for (const [catKey, [, color]] of Object.entries(CATEGORIES)) {
          const catTok = t.category_tokens[catKey] || 0;
          if (catTok <= 0) continue;
          const slice = document.createElement("div");
          slice.className = "flamebar-slice";
          slice.style.background = color;
          slice.style.width = `${((catTok / maxTurnTok) * 100).toFixed(2)}%`;
          slice.title = `${CATEGORIES[catKey][0]}: ${fmtInt(catTok)} tok`;
          track.append(slice);
        }

        const right = document.createElement("span");
        right.className = "mono num";
        right.textContent = `${fmtInt(t.input_tokens)} tok`;

        row.append(lbl, track, right);
        row.addEventListener("click", () => {
          selectedTurnIdx = idx;
          for (const child of turnRows.children) child.setAttribute("aria-current", "false");
          row.setAttribute("aria-current", "true");
          renderSelectedTurn();
        });
        turnRows.append(row);
      });

      renderSelectedTurn();

      // Findings
      const findingsList = document.getElementById("findings-list");
      findingsList.replaceChildren();
      if (!profile.findings.length) {
        const ok = document.createElement("p");
        ok.className = "score-good";
        ok.textContent = "No significant token waste anti-patterns detected.";
        findingsList.append(ok);
      } else {
        for (const f of profile.findings) {
          const box = document.createElement("div");
          box.className = "finding-item";
          const head = document.createElement("div");
          head.className = "finding-head";

          const left = document.createElement("div");
          const pill = document.createElement("span");
          pill.className = `pill pill-${f.severity}`;
          pill.textContent = f.severity;
          const title = document.createElement("strong");
          title.style.marginInlineStart = "0.5rem";
          title.textContent = f.title;
          left.append(pill, title);

          const sav = document.createElement("span");
          sav.className = "mono score-good";
          if (f.estimated_token_savings > 0) {
            sav.textContent = `Save ~${fmtInt(f.estimated_token_savings)} tok`;
          }
          head.append(left, sav);

          const desc = document.createElement("p");
          desc.style.margin = "0.3rem 0";
          desc.style.fontSize = "0.86rem";
          desc.textContent = f.description;

          const rec = document.createElement("p");
          rec.className = "kpi-sub";
          rec.style.margin = "0";
          rec.textContent = `Fix: ${f.recommendation}`;

          box.append(head, desc, rec);
          findingsList.append(box);
        }
      }

      // Tools Table
      const tbody = document.getElementById("tools-tbody");
      tbody.replaceChildren();
      document.getElementById("tools-card").hidden = profile.tools.length === 0;
      for (const tf of profile.tools) {
        const tr = document.createElement("tr");
        const th = document.createElement("th");
        th.scope = "row";
        th.className = "mono";
        th.textContent = tf.name;

        const tdSchema = document.createElement("td");
        tdSchema.className = "num mono";
        tdSchema.textContent = fmtInt(tf.schema_tokens);

        const tdCum = document.createElement("td");
        tdCum.className = "num mono";
        tdCum.textContent = fmtInt(tf.cumulative_schema_tokens);

        const tdCalls = document.createElement("td");
        tdCalls.className = "num mono";
        tdCalls.textContent = fmtInt(tf.call_count);

        const tdOut = document.createElement("td");
        tdOut.className = "num mono";
        tdOut.textContent = fmtInt(tf.output_tokens_total);

        const tdStatus = document.createElement("td");
        const badge = document.createElement("span");
        if (tf.unused) {
          badge.className = "pill pill-unused";
          badge.textContent = "Unused";
        } else if (tf.schema_tokens >= 350) {
          badge.className = "pill pill-bloated";
          badge.textContent = "Bloated";
        } else {
          badge.className = "pill pill-active";
          badge.textContent = "Active";
        }
        tdStatus.append(badge);

        tr.append(th, tdSchema, tdCum, tdCalls, tdOut, tdStatus);
        tbody.append(tr);
      }
    }

    document.getElementById("seg-search").addEventListener("input", renderSelectedTurn);
    catSelect.addEventListener("change", renderSelectedTurn);

    async function handleRawTraceText(rawText, fileName) {
      if (LIVE_API) {
        const res = await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ raw_text: rawText, source_name: fileName }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: "Failed to analyze file." }));
          alert(err.detail || "Failed to analyze trace.");
          return;
        }
        renderProfile(await res.json());
      } else {
        // Offline standalone HTML mode: accept exported SessionProfile JSON directly
        try {
          const obj = JSON.parse(rawText);
          if (obj && Array.isArray(obj.turns) && typeof obj.health_score === "number") {
            renderProfile(obj);
          } else {
            alert("In standalone offline HTML mode, run `ctxprof ui` to parse new raw traces.");
          }
        } catch (_) {
          alert("Run `ctxprof ui` to interactively parse raw JSONL traces.");
        }
      }
    }

    document.getElementById("trace-file-input").addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const text = await file.text();
      await handleRawTraceText(text, file.name);
    });

    document.body.addEventListener("dragover", (e) => { e.preventDefault(); });
    document.body.addEventListener("drop", async (e) => {
      e.preventDefault();
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (!file) return;
      const text = await file.text();
      await handleRawTraceText(text, file.name);
    });

    function loadDemo() {
      const demoJson = JSON.parse(document.getElementById("ctxprof-demo-data").textContent);
      renderProfile(demoJson);
    }
    document.getElementById("demo-btn").addEventListener("click", loadDemo);
    document.getElementById("empty-demo-btn").addEventListener("click", loadDemo);

    const initialData = JSON.parse(document.getElementById("ctxprof-initial-data").textContent);
    renderProfile(initialData);
  </script>
</body>
</html>
"""


def _safe_script_json(data: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script type='application/json'> tag."""
    return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")


def render_standalone_html(
    profile: SessionProfile | None = None,
    *,
    live_api: bool = False,
) -> str:
    """Render a self-contained HTML Context Window Profiler dashboard."""
    demo_profile = analyze_text(_build_demo_trace_json(), source_name="demo-agent-trace.jsonl")
    initial_payload = profile.model_dump(mode="json") if profile is not None else None
    demo_payload = demo_profile.model_dump(mode="json")

    return (
        _HTML_TEMPLATE.replace("__INITIAL_PROFILE_JSON__", _safe_script_json(initial_payload))
        .replace("__DEMO_PROFILE_JSON__", _safe_script_json(demo_payload))
        .replace("__LIVE_API_BOOL__", "true" if live_api else "false")
    )


def create_ui_app(initial_file: str | Path | None = None) -> FastAPI:
    """Create the local FastAPI interactive Context Debugger web server."""
    app = FastAPI(title="ctxprof Web UI", docs_url=None, redoc_url=None)
    preloaded: SessionProfile | None = None
    if initial_file is not None:
        preloaded = analyze_file(initial_file)

    @app.get("/api/health")
    async def ui_health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/demo")
    async def ui_demo() -> JSONResponse:
        demo_profile = analyze_text(_build_demo_trace_json(), source_name="demo-agent-trace.jsonl")
        return JSONResponse(demo_profile.model_dump(mode="json"))

    @app.post("/api/analyze")
    async def ui_analyze(req: AnalyzeRequest) -> JSONResponse:
        try:
            prof = analyze_text(
                req.raw_text,
                source_name=req.source_name,
                model_override=req.model,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return JSONResponse(prof.model_dump(mode="json"))

    @app.get("/", response_class=HTMLResponse)
    async def ui_index() -> HTMLResponse:
        html = render_standalone_html(preloaded, live_api=True)
        return HTMLResponse(content=html)

    return app
