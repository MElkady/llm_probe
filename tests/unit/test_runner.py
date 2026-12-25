from __future__ import annotations

import json
from pathlib import Path

from llm_probe.runner import (
    DEFAULT_REQUESTS,
    DEFAULT_STREAMS,
    RunConfig,
    build_guidellm_command,
    default_max_errors,
)


def _cfg(
    model: str | None = None, streams: int = DEFAULT_STREAMS, requests: int = DEFAULT_REQUESTS
) -> RunConfig:
    return RunConfig(
        url="http://localhost:8000/v1",
        api_key_file=Path("/keys/api.txt"),
        model=model,
        streams=streams,
        requests=requests,
        max_errors=default_max_errors(requests),
        scenarios_jsonl="/tmp/scenarios.jsonl",
        run_dir=Path("/tmp/run"),
    )


def it_builds_full_command() -> None:
    cmd = build_guidellm_command(_cfg(model="llama-3"))
    assert cmd[:2] == ["guidellm", "run"]
    backend = json.loads(cmd[cmd.index("--backend") + 1])
    assert backend == {
        "kind": "openai_http",
        "target": "http://localhost:8000/v1",
        "api_key_file": "/keys/api.txt",
        "request_format": "/v1/chat/completions",
        "validate_backend": False,
        "model": "llama-3",
    }
    constraints = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--constraint"]
    assert [json.loads(c)["kind"] for c in constraints] == ["max_requests", "max_errors"]
    outputs = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--output"]
    assert outputs == [
        "kind=json,path=/tmp/run/benchmarks.json",
        "kind=html,path=/tmp/run/benchmarks.html",
    ]
    assert cmd[-1] == "--disable-console"


def it_omits_model_when_none() -> None:
    cmd = build_guidellm_command(_cfg())
    backend = json.loads(cmd[cmd.index("--backend") + 1])
    assert "model" not in backend


def it_uses_max_errors_default() -> None:
    assert default_max_errors(36) == 9
    assert default_max_errors(8) == 5
