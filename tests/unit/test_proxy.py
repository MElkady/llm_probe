from __future__ import annotations

import json

from llm_probe.proxy import RequestStats, SseEvent, format_line, parse_sse_line


def _chunk(delta: dict[str, str], usage: dict[str, int] | None = None) -> bytes:
    payload: dict[str, object] = {"choices": [{"index": 0, "delta": delta}]}
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}".encode()


def it_format_line_ok() -> None:
    stats = RequestStats(0.412, 6.7, 512, 256, False, 200, None)
    expected_rate = 256 / (6.7 - 0.412)
    assert format_line(7, 36, stats) == (
        f"[ 7/36] ttft 412 ms | {expected_rate:.1f} tok/s | in 512 | out 256 | ok"
    )


def it_format_line_estimated() -> None:
    stats = RequestStats(0.5, 2.5, None, 100, True, 200, None)
    line = format_line(1, 4, stats)
    assert "| in ? |" in line
    assert "out ~100" in line
    assert line.startswith("[1/4]")


def it_format_line_failed_with_status() -> None:
    stats = RequestStats(None, 0.1, None, None, False, 500, None)
    line = format_line(2, 10, stats)
    assert line.endswith("FAILED (500)")
    assert "ttft - |" in line
    assert "- tok/s" in line


def it_format_line_failed_with_error() -> None:
    stats = RequestStats(None, 0.1, None, None, False, None, "connection refused")
    assert format_line(1, 1, stats).endswith("FAILED (connection refused)")


def it_parse_sse_line_content_with_usage() -> None:
    line = _chunk(
        {"content": "Hel"},
        {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
    )
    assert parse_sse_line(line) == SseEvent(True, 8, 3)


def it_parse_sse_line_role_only_has_no_content() -> None:
    event = parse_sse_line(_chunk({"role": "assistant"}))
    assert event == SseEvent(False, None, None)


def it_parse_sse_line_ignores_non_events() -> None:
    assert parse_sse_line(b"data: [DONE]") is None
    assert parse_sse_line(b": ping") is None
    assert parse_sse_line(b"data: {bad") is None
    assert parse_sse_line(b"") is None
