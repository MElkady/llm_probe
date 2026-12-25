from __future__ import annotations

import gzip
import http.client
import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from fake_openai_server import FakeOpenAIServer

from llm_probe.proxy import (
    MeasuringProxy,
    RequestStats,
    SseEvent,
    format_line,
    parse_sse_line,
)

LINE_RE = re.compile(
    r"^\[\s*(\d+)/(\d+)\] ttft (\d+ ms|-) \| (\S+) tok/s \| in (\S+) \| out (\S+) \| (.+)$"
)
BODY = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True})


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


def _request(base_url: str, method: str, path: str, body: str | None = None) -> tuple[int, bytes]:
    parts = urlsplit(base_url)
    conn = http.client.HTTPConnection(parts.hostname or "", parts.port, timeout=10)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def it_proxy_forwards_and_logs_one_line() -> None:
    out = io.StringIO()
    with FakeOpenAIServer() as server, MeasuringProxy(server.url, 4, out) as proxy:
        status, data = _request(proxy.base_url, "POST", "/v1/chat/completions", BODY)
    assert status == 200
    assert b"Hel" in data
    assert b"[DONE]" in data
    lines = out.getvalue().splitlines()
    assert len(lines) == 1
    assert re.match(r"^\[1/4\] ttft \d+ ms \| .* tok/s \| in 8 \| out 3 \| ok$", lines[0])


def it_proxy_keeps_upstream_path_prefix() -> None:
    with FakeOpenAIServer() as server, MeasuringProxy(server.url + "/v1", 1, io.StringIO()) as p:
        assert p.base_url.endswith("/v1")


def it_proxy_passes_get_without_logging() -> None:
    out = io.StringIO()
    with FakeOpenAIServer() as server, MeasuringProxy(server.url, 4, out) as proxy:
        status, data = _request(proxy.base_url, "GET", "/v1/models")
    assert status == 200
    assert json.loads(data)["data"][0]["id"] == "fake"
    assert out.getvalue() == ""


def it_proxy_logs_upstream_500() -> None:
    out = io.StringIO()
    with FakeOpenAIServer(erroring=True) as server, MeasuringProxy(server.url, 4, out) as proxy:
        status, _ = _request(proxy.base_url, "POST", "/v1/chat/completions", BODY)
    assert status == 500
    assert out.getvalue().splitlines()[0].endswith("FAILED (500)")


def it_proxy_returns_502_when_upstream_down() -> None:
    out = io.StringIO()
    with MeasuringProxy("http://127.0.0.1:9", 4, out) as proxy:
        first, _ = _request(proxy.base_url, "POST", "/v1/chat/completions", BODY)
        second, _ = _request(proxy.base_url, "POST", "/v1/chat/completions", BODY)
    assert (first, second) == (502, 502)
    lines = out.getvalue().splitlines()
    assert len(lines) == 2
    assert all("FAILED" in line for line in lines)


def it_proxy_concurrent_lines_do_not_interleave() -> None:
    out = io.StringIO()
    with FakeOpenAIServer() as server, MeasuringProxy(server.url, 8, out) as proxy:
        threads = [
            threading.Thread(
                target=_request, args=(proxy.base_url, "POST", "/v1/chat/completions", BODY)
            )
            for _ in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    lines = out.getvalue().splitlines()
    assert len(lines) == 8
    matches = [LINE_RE.match(line) for line in lines]
    assert all(matches)
    assert sorted(int(m.group(1)) for m in matches if m) == list(range(1, 9))


class _NoUsageHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for text in ("a", "b"):
            chunk = {"choices": [{"index": 0, "delta": {"content": text}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, format: str, *args: object) -> None:
        pass


def it_proxy_estimates_without_usage() -> None:
    stub = ThreadingHTTPServer(("127.0.0.1", 0), _NoUsageHandler)
    stub.daemon_threads = True
    thread = threading.Thread(target=stub.serve_forever, daemon=True)
    thread.start()
    out = io.StringIO()
    try:
        url = f"http://127.0.0.1:{stub.server_address[1]}"
        with MeasuringProxy(url, 1, out) as proxy:
            _request(proxy.base_url, "POST", "/v1/chat/completions", BODY)
    finally:
        stub.shutdown()
        stub.server_close()
        thread.join(timeout=5)
    line = out.getvalue().strip()
    assert "in ?" in line
    assert "out ~2" in line


class _GzipHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        usage = {"prompt_tokens": 5, "completion_tokens": 2}
        data = gzip.compress(json.dumps({"usage": usage}).encode())
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass


def it_proxy_does_not_flag_compressed_body_as_failed() -> None:
    stub = ThreadingHTTPServer(("127.0.0.1", 0), _GzipHandler)
    stub.daemon_threads = True
    thread = threading.Thread(target=stub.serve_forever, daemon=True)
    thread.start()
    out = io.StringIO()
    try:
        url = f"http://127.0.0.1:{stub.server_address[1]}"
        with MeasuringProxy(url, 1, out) as proxy:
            status, _ = _request(proxy.base_url, "POST", "/v1/chat/completions", BODY)
    finally:
        stub.shutdown()
        stub.server_close()
        thread.join(timeout=5)
    assert status == 200
    assert "FAILED" not in out.getvalue()
    assert out.getvalue().strip().endswith("ok")

