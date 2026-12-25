"""Measuring proxy: logs one progress line per finished request."""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestStats:
    ttft_s: float | None
    duration_s: float
    input_tokens: int | None
    output_tokens: int | None
    output_estimated: bool
    status: int | None
    error: str | None


@dataclass(frozen=True)
class SseEvent:
    has_content: bool
    input_tokens: int | None
    output_tokens: int | None


def _failure(stats: RequestStats) -> str | None:
    if stats.error is not None:
        return stats.error
    if stats.status is None or stats.status >= 400:
        return str(stats.status)
    return None


def format_line(index: int, total: int, stats: RequestStats) -> str:
    """One progress line, e.g. ``[ 7/36] ttft 412 ms | 38.2 tok/s | in 512 | out 256 | ok``."""
    ttft = "-" if stats.ttft_s is None else f"{stats.ttft_s * 1000:.0f} ms"
    rate = "-"
    if stats.ttft_s is not None and stats.output_tokens is not None:
        generation_s = stats.duration_s - stats.ttft_s
        if generation_s > 0:
            rate = f"{stats.output_tokens / generation_s:.1f}"
    tokens_in = "?" if stats.input_tokens is None else str(stats.input_tokens)
    if stats.output_tokens is None:
        tokens_out = "-"
    else:
        tokens_out = f"{'~' if stats.output_estimated else ''}{stats.output_tokens}"
    failure = _failure(stats)
    outcome = "ok" if failure is None else f"FAILED ({failure})"
    width = len(str(total))
    return (
        f"[{index:>{width}}/{total}] ttft {ttft} | {rate} tok/s"
        f" | in {tokens_in} | out {tokens_out} | {outcome}"
    )


def parse_sse_line(line: bytes) -> SseEvent | None:
    """Parse one SSE line; ``None`` for anything but a JSON ``data:`` event."""
    text = line.strip()
    if not text.startswith(b"data:"):
        return None
    try:
        payload = json.loads(text[len(b"data:") :])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    choices = payload.get("choices")
    delta = choices[0].get("delta") if isinstance(choices, list) and choices else None
    content = delta.get("content") if isinstance(delta, dict) else None
    usage = payload.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    return SseEvent(
        has_content=isinstance(content, str) and bool(content),
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
    )
