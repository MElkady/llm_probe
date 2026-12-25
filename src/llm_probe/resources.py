"""CPU/memory/GPU sampling for a probe target's process tree.

GPU is optional: ``pynvml`` (the ``gpu`` extra) may be absent (Apple Silicon) or
NVML calls may fail; every GPU accessor then degrades to ``None`` (Review Focus #8).
"""

from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

try:
    import pynvml  # ty: ignore[import-not-found]
except ImportError:
    pynvml = None

__all__ = [
    "GpuProbe",
    "ResourceSample",
    "ResourceSampler",
    "ResourceStats",
    "aggregate",
    "process_tree",
    "render_resources",
    "sample_once",
    "write_samples_csv",
]


@dataclass(frozen=True)
class ResourceSample:
    timestamp: float
    cpu_percent: float
    rss_bytes: int
    gpu_memory_bytes: int | None
    gpu_utilization_percent: float | None


@dataclass(frozen=True)
class ResourceStats:
    pid: int
    cpu_mean: float | None
    cpu_max: float | None
    rss_mean_bytes: int | None
    rss_max_bytes: int | None
    gpu_memory_mean_bytes: int | None
    gpu_memory_max_bytes: int | None
    gpu_utilization_mean: float | None
    gpu_utilization_max: float | None
    pid_exited_early: bool
    sample_count: int


def process_tree(pid: int) -> list[psutil.Process]:
    """The PID itself plus its recursive children."""
    root = psutil.Process(pid)
    return [root, *root.children(recursive=True)]


def sample_once(pid: int, gpu: GpuProbe | None = None) -> ResourceSample:
    """One non-blocking sample; ``cpu_percent`` is the delta since the last read
    (ResourceSampler primes counters at ``start()`` so its first tick is real)."""
    probe = _default_gpu() if gpu is None else gpu
    return _sample_tree(pid, probe)


class GpuProbe:
    """NVML access for device 0; every method returns ``None`` on any failure."""

    def __init__(self) -> None:
        self._handle: Any = None
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._handle = None

    def per_process_memory(self, pids: set[int]) -> int | None:
        """Sum of GPU memory used by the given PIDs; ``None`` if no NVML data
        or none of the PIDs appear on the device."""
        if self._handle is None or pynvml is None:
            return None
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
        except Exception:
            return None
        total = 0
        matched = False
        for proc in procs:
            if proc.pid in pids:
                total += int(proc.usedGpuMemory or 0)
                matched = True
        return total if matched else None

    def device_utilization(self) -> float | None:
        if self._handle is None or pynvml is None:
            return None
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
        except Exception:
            return None
        return float(util.gpu)


_DEFAULT_GPU: GpuProbe | None = None


def _default_gpu() -> GpuProbe:
    global _DEFAULT_GPU
    if _DEFAULT_GPU is None:
        _DEFAULT_GPU = GpuProbe()
    return _DEFAULT_GPU


def _sample_tree(pid: int, gpu: GpuProbe) -> ResourceSample:
    tree = process_tree(pid)
    pids = {proc.pid for proc in tree}
    cpu = 0.0
    rss = 0
    for proc in tree:
        cpu += proc.cpu_percent(None)
        rss += proc.memory_info().rss
    return ResourceSample(
        timestamp=time.time(),
        cpu_percent=cpu,
        rss_bytes=rss,
        gpu_memory_bytes=gpu.per_process_memory(pids),
        gpu_utilization_percent=gpu.device_utilization(),
    )


class ResourceSampler:
    """Daemon-thread sampler; primes CPU counters at ``start()``."""

    def __init__(self, pid: int, interval_s: float = 1.0, gpu: GpuProbe | None = None) -> None:
        self._pid = pid
        self._interval_s = interval_s
        self._gpu = gpu if gpu is not None else _default_gpu()
        self._samples: list[ResourceSample] = []
        self._exited_early = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def pid_exited_early(self) -> bool:
        return self._exited_early

    def start(self) -> None:
        try:
            for proc in process_tree(self._pid):
                proc.cpu_percent(None)  # prime the counters
        except psutil.NoSuchProcess, psutil.AccessDenied:
            self._exited_early = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            try:
                self._samples.append(_sample_tree(self._pid, self._gpu))
            except psutil.NoSuchProcess, psutil.AccessDenied:
                self._exited_early = True
                break

    def stop(self) -> list[ResourceSample]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return list(self._samples)


def aggregate(samples: list[ResourceSample], pid: int, pid_exited_early: bool) -> ResourceStats:
    count = len(samples)
    if count == 0:
        return ResourceStats(
            pid=pid,
            cpu_mean=None,
            cpu_max=None,
            rss_mean_bytes=None,
            rss_max_bytes=None,
            gpu_memory_mean_bytes=None,
            gpu_memory_max_bytes=None,
            gpu_utilization_mean=None,
            gpu_utilization_max=None,
            pid_exited_early=pid_exited_early,
            sample_count=0,
        )
    cpus = [s.cpu_percent for s in samples]
    rss = [s.rss_bytes for s in samples]
    gpumem = [s.gpu_memory_bytes for s in samples if s.gpu_memory_bytes is not None]
    gpuutil = [s.gpu_utilization_percent for s in samples if s.gpu_utilization_percent is not None]
    return ResourceStats(
        pid=pid,
        cpu_mean=sum(cpus) / count,
        cpu_max=max(cpus),
        rss_mean_bytes=int(sum(rss) / count),
        rss_max_bytes=max(rss),
        gpu_memory_mean_bytes=int(sum(gpumem) / len(gpumem)) if gpumem else None,
        gpu_memory_max_bytes=max(gpumem) if gpumem else None,
        gpu_utilization_mean=sum(gpuutil) / len(gpuutil) if gpuutil else None,
        gpu_utilization_max=max(gpuutil) if gpuutil else None,
        pid_exited_early=pid_exited_early,
        sample_count=count,
    )


def write_samples_csv(path: Path, samples: list[ResourceSample]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "timestamp_iso",
                "cpu_percent",
                "rss_bytes",
                "gpu_memory_bytes",
                "gpu_utilization_percent",
            ]
        )
        for s in samples:
            writer.writerow(
                [
                    datetime.fromtimestamp(s.timestamp).isoformat(),
                    s.cpu_percent,
                    s.rss_bytes,
                    "" if s.gpu_memory_bytes is None else s.gpu_memory_bytes,
                    "" if s.gpu_utilization_percent is None else s.gpu_utilization_percent,
                ]
            )


def render_resources(stats: ResourceStats) -> str:
    lines = ["## Resources", ""]
    if stats.sample_count == 0:
        lines.append("No resource samples collected.")
    else:
        lines.append(f"- CPU: mean {_pct(stats.cpu_mean)} / max {_pct(stats.cpu_max)}")
        lines.append(f"- RSS: mean {_mb(stats.rss_mean_bytes)} / max {_mb(stats.rss_max_bytes)}")
        if stats.gpu_memory_mean_bytes is None and stats.gpu_utilization_mean is None:
            lines.append("- GPU: n/a")
        else:
            lines.append(
                f"- GPU memory: mean {_mb(stats.gpu_memory_mean_bytes)}"
                f" / max {_mb(stats.gpu_memory_max_bytes)}"
            )
            lines.append(
                f"- GPU utilization: mean {_pct(stats.gpu_utilization_mean)}"
                f" / max {_pct(stats.gpu_utilization_max)}"
            )
    if stats.pid_exited_early:
        lines.append("- ⚠ Process exited before sampling completed.")
    lines.append("")
    return "\n".join(lines)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}%"


def _mb(value: int | None) -> str:
    return "n/a" if value is None else f"{value / 1_048_576:.1f} MB"
