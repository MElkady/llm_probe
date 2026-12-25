"""Measuring proxy: logs one progress line per finished request."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import TextIO, cast
from urllib.parse import urlsplit

_HOP_BY_HOP = {"connection", "transfer-encoding", "keep-alive", "te", "trailer", "upgrade"}
_DROP_REQUEST = _HOP_BY_HOP | {"host", "content-length"}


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


class _Tracker:
    """Accumulates timing and token data for one proxied request."""

    def __init__(self) -> None:
        self.start = time.monotonic()
        self.first_content: float | None = None
        self.content_events = 0
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.status: int | None = None
        self.error: str | None = None

    def on_event(self, event: SseEvent) -> None:
        if event.has_content:
            self.content_events += 1
            if self.first_content is None:
                self.first_content = time.monotonic()
        if event.input_tokens is not None:
            self.input_tokens = event.input_tokens
        if event.output_tokens is not None:
            self.output_tokens = event.output_tokens

    def on_json_body(self, body: bytes) -> None:
        """Non-streaming response: usage comes from the JSON, TTFT is the total time."""
        try:
            usage = json.loads(body).get("usage")
        except (ValueError, AttributeError):  # undecodable (e.g. gzip) or non-object body
            return
        if isinstance(usage, dict):
            self.input_tokens = usage.get("prompt_tokens")
            self.output_tokens = usage.get("completion_tokens")
        self.first_content = time.monotonic()

    def stats(self) -> RequestStats:
        duration = time.monotonic() - self.start
        failed = self.error is not None or (self.status or 0) >= 400
        estimated = self.output_tokens is None
        output = self.content_events if estimated else self.output_tokens
        return RequestStats(
            ttft_s=None if self.first_content is None else self.first_content - self.start,
            duration_s=duration,
            input_tokens=self.input_tokens,
            output_tokens=None if failed else output,
            output_estimated=estimated,
            status=self.status,
            error=self.error,
        )


class _Server(ThreadingHTTPServer):
    daemon_threads = True  # in-flight handlers must not block shutdown

    def __init__(self, upstream: str, total: int, out: TextIO) -> None:
        parts = urlsplit(upstream)
        self.scheme = parts.scheme
        self.host = parts.hostname or ""
        self.port = parts.port
        self.prefix = parts.path.rstrip("/")
        self.total = total
        self.out = out
        self.lock = threading.Lock()
        self.finished = 0
        super().__init__(("127.0.0.1", 0), _Handler)

    def record(self, stats: RequestStats) -> None:
        with self.lock:
            self.finished += 1
            print(format_line(self.finished, self.total, stats), file=self.out, flush=True)

    def connect(self) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port)


class _Handler(BaseHTTPRequestHandler):
    @property
    def _proxy(self) -> _Server:
        return cast(_Server, self.server)

    def do_GET(self) -> None:
        self._forward(log=False)

    def do_POST(self) -> None:
        self._forward(log=True)

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _forward(self, *, log: bool) -> None:
        tracker = _Tracker()
        headers_sent = False
        conn = self._proxy.connect()
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in _DROP_REQUEST}
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
            tracker.status = resp.status
            self._send_head(resp)
            headers_sent = True
            self._relay(resp, tracker)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            tracker.error = f"{type(exc).__name__}: {exc}"
            if not headers_sent:
                self._send_bad_gateway()
        finally:
            conn.close()
            if log:
                self._proxy.record(tracker.stats())

    def _send_head(self, resp: http.client.HTTPResponse) -> None:
        self.send_response(resp.status)
        for key, value in resp.getheaders():
            if key.lower() not in _HOP_BY_HOP:
                self.send_header(key, value)
        self.end_headers()

    def _send_bad_gateway(self) -> None:
        try:
            self.send_response(502)
            self.send_header("Content-Length", "0")
            self.end_headers()
        except OSError:
            pass

    def _relay(self, resp: http.client.HTTPResponse, tracker: _Tracker) -> None:
        if "text/event-stream" in (resp.getheader("Content-Type") or ""):
            while line := resp.readline():
                self.wfile.write(line)
                self.wfile.flush()
                if (event := parse_sse_line(line)) is not None:
                    tracker.on_event(event)
            return
        data = resp.read()
        self.wfile.write(data)
        self.wfile.flush()
        tracker.on_json_body(data)


class MeasuringProxy:
    """Local forwarding proxy that prints one progress line per finished POST."""

    def __init__(self, upstream_url: str, total_requests: int, out: TextIO | None = None) -> None:
        self._server = _Server(upstream_url, total_requests, out or sys.stderr)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        port = self._server.server_address[1]
        return f"http://127.0.0.1:{port}{self._server.prefix}"

    def __enter__(self) -> MeasuringProxy:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
