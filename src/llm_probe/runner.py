"""Build the `guidellm run` argv and orchestrate a full probe run."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from llm_probe.proxy import MeasuringProxy
from llm_probe.report import RunMeta, RunMetrics, extract_metrics, render_summary
from llm_probe.resources import (
    ResourceSample,
    ResourceSampler,
    aggregate,
    render_resources,
    write_samples_csv,
)

DEFAULT_STREAMS = 1
DEFAULT_REQUESTS = 36
REQUEST_FORMAT = "/v1/chat/completions"
RUN_TIMEOUT_S = 3600


@dataclass(frozen=True)
class RunConfig:
    url: str
    api_key_file: Path
    model: str | None
    streams: int
    requests: int
    max_errors: int
    scenarios_jsonl: str
    run_dir: Path
    timeout_s: int = RUN_TIMEOUT_S
    quiet: bool = False


def default_max_errors(requests: int) -> int:
    return max(5, requests // 4)


def build_guidellm_command(cfg: RunConfig) -> list[str]:
    backend: dict[str, object] = {
        "kind": "openai_http",
        "target": cfg.url,
        "api_key_file": str(cfg.api_key_file),
        "request_format": REQUEST_FORMAT,
        # GuideLLM's default validation GETs /health, which not every engine exposes.
        "validate_backend": False,
    }
    if cfg.model is not None:
        backend["model"] = cfg.model
    profile = {"kind": "concurrent", "streams": cfg.streams, "warmup": 0.1, "cooldown": 0.1}
    constraints = [
        {"kind": "max_requests", "count": cfg.requests},
        {"kind": "max_errors", "count": cfg.max_errors},
    ]
    cmd = ["guidellm", "run", "--backend", json.dumps(backend), "--profile", json.dumps(profile)]
    for constraint in constraints:
        cmd += ["--constraint", json.dumps(constraint)]
    cmd += [
        "--data",
        json.dumps({"kind": "json_file", "path": cfg.scenarios_jsonl}),
        "--metrics",
        json.dumps({"kind": "generative", "sample_size": 0}),
        "--output",
        f"kind=json,path={cfg.run_dir / 'benchmarks.json'}",
        "--output",
        f"kind=html,path={cfg.run_dir / 'benchmarks.html'}",
        "--disable-console",
    ]
    return cmd


def probe(cfg: RunConfig, meta: RunMeta) -> RunMetrics:
    """Run one probe: GuideLLM subprocess, resource sampling, meta + summary files.

    Mutates ``meta.failed`` (nonzero exit, timeout, or any errored request —
    GuideLLM exits 0 even when every request errors, so the exit code alone is
    not enough). Sampler stop is in a ``finally`` so a failed run still gets its
    resources recorded. The full GuideLLM output lands in ``guidellm.log``; a
    failed run prints one curated line to stderr instead of the raw dump.
    """
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(_repeated_jsonl(cfg))
        jsonl_path = Path(fh.name)
    sampler: ResourceSampler | None = ResourceSampler(meta.pid) if meta.pid is not None else None
    samples: list[ResourceSample] = []
    exited_early = False
    failed = False
    output = ""
    try:
        # cfg.scenarios_jsonl holds the JSONL *content*; GuideLLM wants a path.
        if sampler is not None:
            sampler.start()
        try:
            with contextlib.ExitStack() as stack:
                target = cfg.url
                if not cfg.quiet:
                    target = stack.enter_context(MeasuringProxy(cfg.url, cfg.requests)).base_url
                cmd = build_guidellm_command(
                    dataclasses.replace(cfg, url=target, scenarios_jsonl=str(jsonl_path))
                )
                completed = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=cfg.timeout_s
                )
            failed = completed.returncode != 0
            output = completed.stdout + completed.stderr
        except subprocess.TimeoutExpired:
            failed = True
            output = f"guidellm timed out after {cfg.timeout_s} seconds"
        finally:
            if sampler is not None:
                samples = sampler.stop()
                exited_early = sampler.pid_exited_early
        # Full GuideLLM output goes to the run dir; stderr gets one curated line.
        log_path = run_dir / "guidellm.log"
        log_path.write_text(output, encoding="utf-8")
        if failed:
            print(f"error: run failed — full GuideLLM output: {log_path}", file=sys.stderr)
        try:
            metrics = extract_metrics(run_dir / "benchmarks.json")
        except OSError, json.JSONDecodeError:
            metrics = _zero_metrics()
        meta.failed = failed or metrics.errored > 0
        write_meta(run_dir, meta)
        summary = render_summary(meta, metrics)
        if sampler is not None and meta.pid is not None:
            stats = aggregate(samples, meta.pid, exited_early)
            write_samples_csv(run_dir / "resources.csv", samples)
            summary += "\n" + render_resources(stats)
        (run_dir / "summary.md").write_text(summary, encoding="utf-8")
        return metrics
    finally:
        jsonl_path.unlink(missing_ok=True)


def new_run_dir(results_dir: Path, run_name: str) -> Path:
    """``results_dir/run_name``, cleared first so re-runs overwrite cleanly.

    Raises ``ValueError`` when ``run_name`` is not a single directory name
    inside ``results_dir`` (defense in depth; the CLI validates first).
    """
    run_dir = results_dir / run_name
    if run_dir.resolve().parent != results_dir.resolve():
        raise ValueError(f"run_name {run_name!r} escapes {results_dir}")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_meta(run_dir: Path, meta: RunMeta) -> None:
    (run_dir / "meta.json").write_text(
        json.dumps(dataclasses.asdict(meta), indent=2), encoding="utf-8"
    )


def read_meta(run_dir: Path) -> RunMeta:
    data = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    return RunMeta(**data)


def _repeated_jsonl(cfg: RunConfig) -> str:
    """Cycle the scenario rows up to ``cfg.requests``.

    GuideLLM's json_file dataset caps requests at the row count (verified
    empirically), and the spec wants the workload run repeatedly so instability
    shows up.
    """
    lines = [line for line in cfg.scenarios_jsonl.splitlines() if line.strip()]
    if not lines or cfg.requests <= 0:
        return cfg.scenarios_jsonl
    rounds = -(-cfg.requests // len(lines))
    return "\n".join((lines * rounds)[: cfg.requests]) + "\n"


def _zero_metrics() -> RunMetrics:
    return RunMetrics(
        ttft_p50_ms=None,
        ttft_p95_ms=None,
        output_tokens_per_s_mean=None,
        successful=0,
        errored=0,
        incomplete=0,
        wall_seconds=None,
    )
