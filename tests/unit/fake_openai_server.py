"""Fake OpenAI-compatible SSE server for orchestration tests (stdlib only)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType

CHUNKS = ["Hel", "lo!", "!"]


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = json.dumps({"data": [{"id": "fake"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if getattr(self.server, "hang", False):
            time.sleep(60)  # daemon thread; never answers
            return
        if getattr(self.server, "erroring", False):
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        last = len(CHUNKS) - 1
        for i, chunk in enumerate(CHUNKS):
            delta = {"role": "assistant", "content": chunk} if i == 0 else {"content": chunk}
            payload = {
                "id": "chatcmpl-fake",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "fake",
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": "stop" if i == last else None}
                ],
                "usage": {
                    "prompt_tokens": 8,
                    "completion_tokens": len(CHUNKS),
                    "total_tokens": 8 + len(CHUNKS),
                },
            }
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, format: str, *args: object) -> None:
        pass


class _Server(ThreadingHTTPServer):
    erroring: bool
    hang: bool
    daemon_threads = True  # don't join sleeping handlers on close

    def __init__(self, erroring: bool, hang: bool = False) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.erroring = erroring
        self.hang = hang


class FakeOpenAIServer:
    """Context manager: stdlib server on a random port; ``erroring=True`` → HTTP 500s,
    ``hang=True`` → accepts and never answers."""

    def __init__(self, *, erroring: bool = False, hang: bool = False) -> None:
        self._server = _Server(erroring, hang)
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        _, port = self._server.server_address[:2]
        return f"http://127.0.0.1:{port}"

    def __enter__(self) -> FakeOpenAIServer:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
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
        if self._thread is not None:
            self._thread.join(timeout=5)
