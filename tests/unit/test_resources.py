from __future__ import annotations

import csv
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil
import pytest

from llm_probe import resources
from llm_probe.resources import (
    ResourceSample,
    ResourceSampler,
    aggregate,
    process_tree,
    render_resources,
    sample_once,
    write_samples_csv,
)


def _sample(
    cpu: float = 1.0,
    rss: int = 1024,
    gpumem: int | None = None,
    gpuutil: float | None = None,
    ts: float = 1000.0,
) -> ResourceSample:
    return ResourceSample(
        timestamp=ts,
        cpu_percent=cpu,
        rss_bytes=rss,
        gpu_memory_bytes=gpumem,
        gpu_utilization_percent=gpuutil,
    )


def it_samples_own_process() -> None:
    pid = os.getpid()
    assert pid in {p.pid for p in process_tree(pid)}
    sample = sample_once(pid)
    assert sample.rss_bytes > 0
    assert sample.cpu_percent >= 0
    assert sample.timestamp > 0


def it_sampler_detects_exited_pid() -> None:
    proc = subprocess.Popen(["sleep", "0.3"])
    sampler = ResourceSampler(proc.pid, interval_s=0.05)
    sampler.start()
    time.sleep(0.6)
    samples = sampler.stop()
    assert sampler.pid_exited_early is True
    assert all(s.timestamp > 0 for s in samples)


def it_sampler_survives_access_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Denied:
        pid = 5

        def cpu_percent(self, _: object) -> float:
            raise psutil.AccessDenied()

    monkeypatch.setattr(resources, "process_tree", lambda pid: [_Denied()])
    sampler = ResourceSampler(5, interval_s=0.05)
    sampler.start()
    time.sleep(0.15)
    samples = sampler.stop()
    assert sampler.pid_exited_early is True
    assert samples == []


def it_aggregate_means_and_maxes() -> None:
    samples = [
        _sample(cpu=10.0, rss=100, gpumem=8, gpuutil=1.0),
        _sample(cpu=30.0, rss=300, gpumem=12, gpuutil=3.0),
    ]
    stats = aggregate(samples, pid=1, pid_exited_early=False)
    assert stats.sample_count == 2
    assert stats.cpu_mean == 20.0
    assert stats.cpu_max == 30.0
    assert stats.rss_mean_bytes == 200
    assert stats.rss_max_bytes == 300
    assert stats.gpu_memory_mean_bytes == 10
    assert stats.gpu_memory_max_bytes == 12
    assert stats.gpu_utilization_mean == 2.0
    assert stats.gpu_utilization_max == 3.0

    empty = aggregate([], pid=1, pid_exited_early=True)
    assert empty.sample_count == 0
    assert empty.cpu_mean is None
    assert empty.cpu_max is None
    assert empty.rss_mean_bytes is None
    assert empty.rss_max_bytes is None
    assert empty.gpu_memory_mean_bytes is None
    assert empty.gpu_utilization_mean is None
    assert empty.pid_exited_early is True


def it_csv_roundtrip(tmp_path: Path) -> None:
    ts = 1797802648.25
    samples = [
        _sample(ts=ts, cpu=12.5, rss=2048, gpumem=None, gpuutil=None),
        _sample(ts=ts + 1, cpu=30.0, rss=4096, gpumem=1024, gpuutil=5.5),
    ]
    path = tmp_path / "samples.csv"
    write_samples_csv(path, samples)
    rows = list(csv.reader(path.open(encoding="utf-8")))
    assert rows[0] == [
        "timestamp_iso",
        "cpu_percent",
        "rss_bytes",
        "gpu_memory_bytes",
        "gpu_utilization_percent",
    ]
    assert rows[1][0] == datetime.fromtimestamp(ts).isoformat()
    assert rows[1][3] == ""
    assert rows[1][4] == ""
    assert float(rows[1][1]) == 12.5
    assert int(rows[1][2]) == 2048
    assert rows[2][3] == "1024"
    assert float(rows[2][4]) == 5.5


def it_render_says_na_without_gpu() -> None:
    stats = aggregate([_sample()], pid=1, pid_exited_early=False)
    out = render_resources(stats)
    assert "GPU" in out
    assert "n/a" in out
    assert "CPU" in out

    gpu_stats = aggregate([_sample(gpumem=64, gpuutil=2.0)], pid=1, pid_exited_early=False)
    assert "n/a" not in render_resources(gpu_stats)


def it_render_warns_when_pid_exited_early() -> None:
    stats = aggregate([], pid=1, pid_exited_early=True)
    assert "Process exited before sampling completed" in render_resources(stats)


def it_gpu_probe_degrades_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resources, "pynvml", None)
    probe = resources.GpuProbe()
    assert probe.per_process_memory({1, 2}) is None
    assert probe.device_utilization() is None
