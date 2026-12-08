"""Integration tests for the streaming HTTP capture proxy and FastAPI Web UI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from ctxprof.models import Provider
from ctxprof.proxy import create_proxy_app, resolve_upstream_route
from ctxprof.ui import create_ui_app, render_standalone_html


def test_resolve_upstream_routes() -> None:
    assert resolve_upstream_route("/openai/v1/chat/completions") == (
        Provider.OPENAI,
        "https://api.openai.com/v1/chat/completions",
    )
    assert resolve_upstream_route("/v1/messages") == (
        Provider.ANTHROPIC,
        "https://api.anthropic.com/v1/messages",
    )
    assert resolve_upstream_route("/v1beta/models/gemini-2.5-flash:generateContent") == (
        Provider.GEMINI,
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
    )


@pytest.mark.asyncio
async def test_proxy_captures_json_and_streaming_sse(tmp_path: Path) -> None:
    def mock_upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"world!"}}],"usage":{"prompt_tokens":18,"completion_tokens":4}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Non-stream reply"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    out_jsonl = tmp_path / "captured.jsonl"
    proxy_app, store = create_proxy_app(
        output_path=out_jsonl,
        transport=httpx.MockTransport(mock_upstream),
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_app),
        base_url="http://proxy.local",
    ) as client:
        # 1. Non-streaming call
        r1 = await client.post(
            "/openai/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Ping"}]},
        )
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "Non-stream reply"

        # 2. Streaming SSE call
        r2 = await client.post(
            "/openai/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "stream": True,
                "messages": [{"role": "user", "content": "Stream please"}],
            },
        )
        assert r2.status_code == 200
        assert "Hello " in r2.text

        # 3. Live profile endpoint
        prof_resp = await client.get("/_ctxprof/profile")
        assert prof_resp.status_code == 200
        prof_data = prof_resp.json()
        assert prof_data["turn_count"] == 2

    assert len(store.records) == 2
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    second_env = json.loads(lines[1])
    assert second_env["response"]["choices"][0]["message"]["content"] == "Hello world!"


@pytest.mark.asyncio
async def test_web_ui_endpoints_and_xss_safe_html() -> None:
    ui_app = create_ui_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=ui_app),
        base_url="http://ui.local",
    ) as client:
        index_res = await client.get("/")
        assert index_res.status_code == 200
        assert "<dialog" in index_res.text

        analyze_res = await client.post(
            "/api/analyze",
            json={
                "raw_text": json.dumps(
                    {
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "</script><script>alert(1)</script>"}],
                    }
                ),
                "source_name": "xss-check.json",
            },
        )
        assert analyze_res.status_code == 200
        data = analyze_res.json()
        assert data["turn_count"] == 1

        bad_res = await client.post("/api/analyze", json={"raw_text": "   "})
        assert bad_res.status_code == 400

    html = render_standalone_html()
    assert "</script><script>" not in html
