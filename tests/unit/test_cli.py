from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path

import psutil
import pytest

from llm_probe import cli
from llm_probe.report import RunMeta, RunMetrics
from llm_probe.runner import RunConfig

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "benchmarks_sample.json"


def _fake_probe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    metrics: RunMetrics | None = None,
    failed: bool = False,
) -> list[tuple[RunConfig, RunMeta]]:
    calls: list[tuple[RunConfig, RunMeta]] = []

    def fake(cfg: RunConfig, meta: RunMeta) -> RunMetrics:
        calls.append((cfg, meta))
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        (cfg.run_dir / "summary.md").write_text("# fake summary\n", encoding="utf-8")
        if failed:
            meta.failed = True
        return metrics or RunMetrics(None, None, None, 1, 0, 0, 1.0)

    monkeypatch.setattr(cli, "probe", fake)
    return calls


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def it_exits_2_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("LLM_PROBE_API_KEY", raising=False)
    rc = cli.main(
        ["run", "--url", "http://x/v1", "--run-name", "r", "--results-dir", str(tmp_path)]
    )
    assert rc == 2
    assert "LLM_PROBE_API_KEY" in capsys.readouterr().err


def it_exits_2_on_dead_pid(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    dead = _dead_pid()
    rc = cli.main(
        [
            "run",
            "--url",
            "http://x/v1",
            "--run-name",
            "r",
            "--pid",
            str(dead),
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 2
    assert str(dead) in capsys.readouterr().err


def it_passes_streams_requests_and_pid_through(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    calls = _fake_probe(monkeypatch)
    rc = cli.main(
        [
            "run",
            "--url",
            "http://x/v1",
            "--run-name",
            "r",
            "--streams",
            "7",
            "--requests",
            "11",
            "--pid",
            str(os.getpid()),
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    cfg, meta = calls[0]
    assert cfg.streams == 7
    assert cfg.requests == 11
    assert meta.pid == os.getpid()


def it_compare_with_unknown_run_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    _fake_probe(monkeypatch)
    rc = cli.main(
        [
            "run",
            "--url",
            "http://x/v1",
            "--run-name",
            "cur",
            "--compare-with",
            "ghost",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 2
    assert "ghost" in capsys.readouterr().err


def it_compare_flow_prints_comparison(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    prev_dir = tmp_path / "prev"
    prev_dir.mkdir(parents=True)
    (prev_dir / "benchmarks.json").write_text(
        _FIXTURE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    prev_meta = RunMeta(
        run_name="prev",
        url="http://x/v1",
        streams=4,
        requests=36,
        model=None,
        scenario_hash="old-hash",
        timestamp="t",
        failed=False,
        pid=None,
    )
    (prev_dir / "meta.json").write_text(json.dumps(dataclasses.asdict(prev_meta)), encoding="utf-8")
    cur_metrics = RunMetrics(
        ttft_p50_ms=60.0,
        ttft_p95_ms=170.0,
        output_tokens_per_s_mean=45.0,
        successful=2,
        errored=0,
        incomplete=0,
        wall_seconds=6.0,
    )
    _fake_probe(monkeypatch, metrics=cur_metrics)
    rc = cli.main(
        [
            "run",
            "--url",
            "http://x/v1",
            "--run-name",
            "cur",
            "--compare-with",
            "prev",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "-50.0%" in out  # fixture TTFT p50 120 → 60
    assert "scenario sets differ (hash mismatch)" in out


@pytest.mark.parametrize("name", ["", ".", "..", "a/b"])
def it_exits_2_on_bad_run_name(
    name: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    _fake_probe(monkeypatch)
    rc = cli.main(
        ["run", "--url", "http://x/v1", "--run-name", name, "--results-dir", str(tmp_path)]
    )
    assert rc == 2
    assert "--run-name" in capsys.readouterr().err


def it_exits_2_on_traversal_compare_with(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    _fake_probe(monkeypatch)
    rc = cli.main(
        [
            "run",
            "--url",
            "http://x/v1",
            "--run-name",
            "cur",
            "--compare-with",
            "../x",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 2
    assert "--compare-with" in capsys.readouterr().err


def it_exits_2_on_inaccessible_pid(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")

    class _Denied:
        def cpu_percent(self, _: object) -> float:
            raise psutil.AccessDenied()

    monkeypatch.setattr(psutil, "Process", lambda pid: _Denied())
    rc = cli.main(
        [
            "run",
            "--url",
            "http://x/v1",
            "--run-name",
            "r",
            "--pid",
            "1",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 2
    assert "--pid" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "value"),
    [("streams", "0"), ("streams", "-1"), ("requests", "0"), ("requests", "-5"), ("timeout", "0")],
)
def it_exits_2_on_nonpositive_numeric_flag(
    flag: str,
    value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    _fake_probe(monkeypatch)
    rc = cli.main(
        [
            "run",
            "--url",
            "http://x/v1",
            "--run-name",
            "r",
            f"--{flag}",
            value,
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 2
    assert f"--{flag}" in capsys.readouterr().err


def it_exit_1_on_unreachable_server(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    rc = cli.main(
        [
            "run",
            "--url",
            "http://127.0.0.1:9/v1",
            "--run-name",
            "dead",
            "--requests",
            "4",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 1
    assert "error: run failed" in capsys.readouterr().err


def it_compare_with_prev_without_benchmarks_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    _fake_probe(monkeypatch)
    prev = tmp_path / "prev"
    prev.mkdir()
    prev_meta = RunMeta(
        run_name="prev",
        url="http://x/v1",
        streams=4,
        requests=36,
        model=None,
        scenario_hash="h",
        timestamp="t",
        failed=False,
        pid=None,
    )
    (prev / "meta.json").write_text(json.dumps(dataclasses.asdict(prev_meta)), encoding="utf-8")
    rc = cli.main(
        [
            "run",
            "--url",
            "http://x/v1",
            "--run-name",
            "cur",
            "--compare-with",
            "prev",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 2
    assert "prev" in capsys.readouterr().err


def it_compare_validated_before_probe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    _fake_probe(monkeypatch)
    rc = cli.main(
        [
            "run",
            "--url",
            "http://x/v1",
            "--run-name",
            "cur",
            "--compare-with",
            "ghost",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 2
    assert not (tmp_path / "cur").exists()  # nothing wiped or created before validation


def it_bundled_scenarios_work_from_any_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    _fake_probe(monkeypatch)
    monkeypatch.chdir(tmp_path)
    rc = cli.main(
        ["run", "--url", "http://x/v1", "--run-name", "r", "--results-dir", str(tmp_path / "res")]
    )
    assert rc == 0


@pytest.mark.parametrize(("extra", "expected"), [([], False), (["--quiet"], True)])
def it_passes_quiet_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra: list[str], expected: bool
) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    calls = _fake_probe(monkeypatch)
    rc = cli.main(
        ["run", "--url", "http://x/v1", "--run-name", "r", "--results-dir", str(tmp_path), *extra]
    )
    assert rc == 0
    assert calls[0][0].quiet is expected


def it_exit_1_on_failed_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LLM_PROBE_API_KEY", "k")
    _fake_probe(monkeypatch, failed=True)
    rc = cli.main(
        ["run", "--url", "http://x/v1", "--run-name", "r", "--results-dir", str(tmp_path)]
    )
    assert rc == 1
