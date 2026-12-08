"""Transparent HTTP/SSE capture proxy for OpenAI, Anthropic, and Gemini APIs."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from ctxprof.analyzer import analyze_records
from ctxprof.models import Provider, TurnRecord
from ctxprof.parsers import parse_turn_object

DEFAULT_UPSTREAMS: dict[Provider, str] = {
    Provider.OPENAI: "https://api.openai.com",
    Provider.ANTHROPIC: "https://api.anthropic.com",
    Provider.GEMINI: "https://generativelanguage.googleapis.com",
}

_HOP_BY_HOP_HEADERS = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "accept-encoding",
}


def resolve_upstream_route(
    path: str,
    upstreams: dict[Provider, str] | None = None,
) -> tuple[Provider, str]:
    """Map an incoming proxy path to `(Provider, target_upstream_url)`."""
    merged = {**DEFAULT_UPSTREAMS, **(upstreams or {})}
    clean = "/" + path.lstrip("/")

    if clean.startswith("/openai/"):
        sub = clean.removeprefix("/openai")
        return Provider.OPENAI, f"{merged[Provider.OPENAI].rstrip('/')}{sub}"
    if clean.startswith("/anthropic/"):
        sub = clean.removeprefix("/anthropic")
        return Provider.ANTHROPIC, f"{merged[Provider.ANTHROPIC].rstrip('/')}{sub}"
    if clean.startswith("/gemini/"):
        sub = clean.removeprefix("/gemini")
        return Provider.GEMINI, f"{merged[Provider.GEMINI].rstrip('/')}{sub}"

    # Prefix-less auto-routing based on standard SDK endpoint paths
    if clean.startswith("/v1/messages"):
        return Provider.ANTHROPIC, f"{merged[Provider.ANTHROPIC].rstrip('/')}{clean}"
    if clean.startswith(("/v1beta/", "/v1alpha/")):
        return Provider.GEMINI, f"{merged[Provider.GEMINI].rstrip('/')}{clean}"
    return Provider.OPENAI, f"{merged[Provider.OPENAI].rstrip('/')}{clean}"


def reconstruct_sse_response(raw_text: str, provider: Provider) -> dict[str, Any]:
    """Reassemble streamed SSE chunks into a synthetic response payload for token profiling."""
    events: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        data_str = stripped.removeprefix("data:").strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            obj = json.loads(data_str)
            if isinstance(obj, dict):
                events.append(obj)
        except json.JSONDecodeError:
            continue

    if not events:
        return {}

    if provider == Provider.ANTHROPIC:
        text_parts: list[str] = []
        usage: dict[str, Any] = {}
        for ev in events:
            ev_type = ev.get("type")
            if ev_type == "message_start" and isinstance(ev.get("message"), dict):
                msg_usage = ev["message"].get("usage")
                if isinstance(msg_usage, dict):
                    usage.update(msg_usage)
            elif ev_type == "content_block_delta" and isinstance(ev.get("delta"), dict):
                delta = ev["delta"]
                if "text" in delta:
                    text_parts.append(str(delta["text"]))
            elif ev_type == "message_delta" and isinstance(ev.get("usage"), dict):
                usage.update(ev["usage"])
        return {
            "content": [{"type": "text", "text": "".join(text_parts)}] if text_parts else [],
            "usage": usage,
        }

    if provider == Provider.GEMINI:
        text_parts = []
        usage_meta: dict[str, Any] = {}
        for ev in events:
            if isinstance(ev.get("usageMetadata"), dict):
                usage_meta = ev["usageMetadata"]
            for cand in ev.get("candidates") or []:
                if isinstance(cand, dict) and isinstance(cand.get("content"), dict):
                    for part in cand["content"].get("parts") or []:
                        if isinstance(part, dict) and "text" in part:
                            text_parts.append(str(part["text"]))
        return {
            "candidates": [{"content": {"role": "model", "parts": [{"text": "".join(text_parts)}]}}],
            "usageMetadata": usage_meta,
        }

    # OpenAI Chat Completions / Responses SSE
    content_chunks: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    usage = {}
    for ev in events:
        if isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
        for choice in ev.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            if delta.get("content"):
                content_chunks.append(str(delta["content"]))
            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                idx = int(tc.get("index", 0))
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if isinstance(fn, dict):
                    if fn.get("name"):
                        entry["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += str(fn["arguments"])

    message: dict[str, Any] = {"role": "assistant", "content": "".join(content_chunks)}
    if tool_calls_by_idx:
        message["tool_calls"] = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    result: dict[str, Any] = {"choices": [{"message": message}]}
    if usage:
        result["usage"] = usage
    return result


class CaptureStore:
    """Thread-safe in-memory and JSONL file recorder for captured proxy turns."""

    def __init__(self, output_path: Path | None = None) -> None:
        self.output_path = output_path
        self.records: list[TurnRecord] = []
        self.raw_envelopes: list[dict[str, Any]] = []

    def record(
        self,
        *,
        provider: Provider,
        request_obj: dict[str, Any],
        response_obj: dict[str, Any] | None,
        latency_ms: float,
    ) -> TurnRecord:
        """Persist a captured request/response pair and return its normalized TurnRecord."""
        envelope: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "provider": provider.value,
            "latency_ms": round(latency_ms, 2),
            "request": request_obj,
            "response": response_obj or {},
        }
        self.raw_envelopes.append(envelope)
        turn = parse_turn_object(envelope, turn_index=len(self.records) + 1)
        self.records.append(turn)

        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(envelope, ensure_ascii=False) + "\n")
        return turn


def create_proxy_app(
    *,
    output_path: str | Path | None = None,
    upstreams: dict[Provider, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[FastAPI, CaptureStore]:
    """Create a FastAPI transparent LLM proxy application and its CaptureStore."""
    store = CaptureStore(Path(output_path) if output_path else None)
    app = FastAPI(title="ctxprof Live Capture Proxy", docs_url=None, redoc_url=None)

    @app.get("/_ctxprof/health")
    async def proxy_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "captured_turns": len(store.records),
            "output_path": str(store.output_path) if store.output_path else None,
        }

    @app.get("/_ctxprof/profile")
    async def proxy_profile() -> Response:
        if not store.records:
            return JSONResponse({"turn_count": 0, "turns": [], "findings": []})
        profile = analyze_records(store.records, source_name="live-proxy")
        return JSONResponse(profile.model_dump(mode="json"))

    @app.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    )
    async def forward_request(full_path: str, request: Request) -> Response:
        provider, target_url = resolve_upstream_route(full_path, upstreams=upstreams)
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"

        raw_body = await request.body()
        req_json: dict[str, Any] | None = None
        if raw_body:
            try:
                parsed = json.loads(raw_body)
                if isinstance(parsed, dict):
                    req_json = parsed
            except json.JSONDecodeError:
                req_json = None

        forward_headers = {
            k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS
        }

        start = time.perf_counter()
        client = httpx.AsyncClient(timeout=httpx.Timeout(120.0), transport=transport)
        upstream_req = client.build_request(
            method=request.method,
            url=target_url,
            headers=forward_headers,
            content=raw_body,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
        content_type = upstream_resp.headers.get("content-type", "")
        resp_headers = {
            k: v
            for k, v in upstream_resp.headers.items()
            if k.lower() not in _HOP_BY_HOP_HEADERS
        }

        if "text/event-stream" in content_type.lower():
            collected_chunks: list[bytes] = []

            async def stream_and_capture() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        collected_chunks.append(chunk)
                        yield chunk
                finally:
                    await upstream_resp.aclose()
                    await client.aclose()
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    if req_json is not None:
                        raw_sse = b"".join(collected_chunks).decode("utf-8", errors="replace")
                        reconstructed = reconstruct_sse_response(raw_sse, provider)
                        store.record(
                            provider=provider,
                            request_obj=req_json,
                            response_obj=reconstructed,
                            latency_ms=elapsed_ms,
                        )

            return StreamingResponse(
                stream_and_capture(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type=content_type,
            )

        try:
            resp_bytes = await upstream_resp.aread()
        finally:
            await upstream_resp.aclose()
            await client.aclose()

        elapsed_ms = (time.perf_counter() - start) * 1000
        if req_json is not None:
            resp_json: dict[str, Any] | None = None
            try:
                loaded = json.loads(resp_bytes)
                if isinstance(loaded, dict):
                    resp_json = loaded
            except json.JSONDecodeError:
                resp_json = None
            store.record(
                provider=provider,
                request_obj=req_json,
                response_obj=resp_json,
                latency_ms=elapsed_ms,
            )

        return Response(
            content=resp_bytes,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=content_type or None,
        )

    return app, store
