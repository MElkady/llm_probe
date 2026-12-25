from __future__ import annotations

import os
import re
import time
from pathlib import Path

import pytest
from fake_openai_server import FakeOpenAIServer

from llm_probe.report import RunMeta
from llm_probe.runner import (
    RUN_TIMEOUT_S,
    RunConfig,
    default_max_errors,
    new_run_dir,
    probe,
    read_meta,
    write_meta,
)
from llm_probe.scenarios import Scenario, to_guidellm_jsonl


def _setup(
    tmp_path: Path,
    url: str,
    *,
    requests: int = 4,
    streams: int = 1,
    pid: int | None = None,
    run_name: str = "run",
    timeout_s: int = RUN_TIMEOUT_S,
    quiet: bool = False,
) -> tuple[RunConfig, RunMeta]:
    key_file = tmp_path / "api_key.txt"
    key_file.write_text("test-key", encoding="utf-8")
    cfg = RunConfig(
        url=url,
        api_key_file=key_file,
        model=None,
        streams=streams,
        requests=requests,
        max_errors=default_max_errors(requests),
        scenarios_jsonl=to_guidellm_jsonl([Scenario("s1", None, "Say hello in five words.")]),
        run_dir=new_run_dir(tmp_path / "results", run_name),
        timeout_s=timeout_s,
        quiet=quiet,
    )
    meta = RunMeta(
        run_name=run_name,
        url=url,
        streams=streams,
        requests=requests,
        model=None,
        scenario_hash="h1",
        timestamp="2026-12-20T12:00:00+00:00",
        failed=False,
        pid=pid,
    )
    return cfg, meta


def it_probe_writes_meta_and_summary(tmp_path: Path) -> None:
    with FakeOpenAIServer() as server:
        cfg, meta = _setup(tmp_path, server.url)
        start = time.monotonic()
        metrics = probe(cfg, meta)
        assert time.monotonic() - start < 120
    assert meta.failed is False
    assert metrics.successful >= 4
    assert (cfg.run_dir / "benchmarks.json").exists()
    assert (cfg.run_dir / "meta.json").exists()
    summary = (cfg.run_dir / "summary.md").read_text(encoding="utf-8")
    assert "**Status:** OK" in summary
    assert "TTFT p50" in summary


def it_probe_prints_progress_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with FakeOpenAIServer() as server:
        cfg, meta = _setup(tmp_path, server.url, requests=4)
        probe(cfg, meta)
    lines = [ln for ln in capsys.readouterr().err.splitlines() if "ttft" in ln]
    assert len(lines) == 4
    assert all(re.match(r"^\[\d/4\] ttft ", ln) for ln in lines)
    assert meta.url == server.url


def it_probe_quiet_prints_no_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with FakeOpenAIServer() as server:
        cfg, meta = _setup(tmp_path, server.url, quiet=True)
        probe(cfg, meta)
    assert "ttft" not in capsys.readouterr().err
    assert meta.failed is False


def it_probe_marks_failed_on_erroring_server(tmp_path: Path) -> None:
    with FakeOpenAIServer(erroring=True) as server:
        cfg, meta = _setup(tmp_path, server.url, requests=8)
        start = time.monotonic()
        metrics = probe(cfg, meta)
        assert time.monotonic() - start < 120
    assert meta.failed is True
    assert metrics.errored > 0
    assert (cfg.run_dir / "meta.json").exists()
    assert "**Status:** FAILED" in (cfg.run_dir / "summary.md").read_text(encoding="utf-8")


def it_probe_fails_on_unreachable_server(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, meta = _setup(tmp_path, "http://127.0.0.1:9", requests=4)
    probe(cfg, meta)
    assert meta.failed is True
    assert (cfg.run_dir / "guidellm.log").exists()
    assert "error: run failed" in capsys.readouterr().err


def it_probe_fails_on_timeout(tmp_path: Path) -> None:
    with FakeOpenAIServer(hang=True) as server:
        cfg, meta = _setup(tmp_path, server.url, requests=4, timeout_s=2)
        start = time.monotonic()
        probe(cfg, meta)
        assert time.monotonic() - start < 60
    assert meta.failed is True
    assert "timed out" in (cfg.run_dir / "guidellm.log").read_text(encoding="utf-8")
    assert "**Status:** FAILED" in (cfg.run_dir / "summary.md").read_text(encoding="utf-8")


def it_probe_with_pid_records_resources(tmp_path: Path) -> None:
    with FakeOpenAIServer() as server:
        cfg, meta = _setup(tmp_path, server.url, pid=os.getpid())
        start = time.monotonic()
        probe(cfg, meta)
        assert time.monotonic() - start < 120
    assert (cfg.run_dir / "resources.csv").exists()
    summary = (cfg.run_dir / "summary.md").read_text(encoding="utf-8")
    assert "## Resources" in summary


def it_new_run_dir_clears_stale_files(tmp_path: Path) -> None:
    run_dir = new_run_dir(tmp_path / "results", "run")
    (run_dir / "stale.txt").write_text("old", encoding="utf-8")
    again = new_run_dir(tmp_path / "results", "run")
    assert again == run_dir
    assert again.is_dir()
    assert not (again / "stale.txt").exists()


@pytest.mark.parametrize("name", ["", ".", "..", "../x", "a/b"])
def it_new_run_dir_rejects_traversal(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        new_run_dir(tmp_path, name)


def it_read_meta_roundtrips_incl_pid(tmp_path: Path) -> None:
    meta = RunMeta(
        run_name="r",
        url="http://x/v1",
        streams=2,
        requests=9,
        model="m",
        scenario_hash="h",
        timestamp="t",
        failed=True,
        pid=4242,
    )
    write_meta(tmp_path, meta)
    assert read_meta(tmp_path) == meta
