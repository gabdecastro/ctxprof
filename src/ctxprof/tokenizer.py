"""Token counting utilities with tiktoken and offline fallback."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

import tiktoken

from ctxprof.pricing import resolve_model_spec

_TOKEN_SPLIT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@lru_cache(maxsize=8)
def _load_encoding(encoding_name: str) -> tiktoken.Encoding | None:
    """Attempt to load a tiktoken BPE encoding, returning None if offline/unavailable."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except (ValueError, OSError, RuntimeError):
        return None


def heuristic_token_count(text: str) -> int:
    """Deterministic BPE-calibrated fallback token estimator when offline."""
    if not text:
        return 0
    pieces = _TOKEN_SPLIT_RE.findall(text)
    count = 0
    for piece in pieces:
        length = len(piece)
        if length <= 4:
            count += 1
        else:
            count += (length + 3) // 4
    return max(1, count)


def count_tokens(text: str, model: str | None = None) -> int:
    """Count tokens for text using the model's BPE encoding or offline fallback."""
    if not text:
        return 0
    spec = resolve_model_spec(model)
    enc = _load_encoding(spec.encoding)
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return heuristic_token_count(text)


def serialize_for_token_count(value: Any) -> str:
    """Deterministically serialize arbitrary JSON structures for token profiling."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False)


def count_json_tokens(value: Any, model: str | None = None, overhead: int = 4) -> int:
    """Count tokens consumed by a structured object (e.g., tool schema or tool call)."""
    serialized = serialize_for_token_count(value)
    if not serialized:
        return 0
    return count_tokens(serialized, model=model) + overhead
