"""llm-probe CLI: ``llm-probe run --url URL --run-name NAME [flags]``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import psutil
import yaml

from llm_probe.report import RunMeta, RunMetrics, extract_metrics, render_comparison
from llm_probe.runner import (
    DEFAULT_REQUESTS,
    DEFAULT_STREAMS,
    RUN_TIMEOUT_S,
    RunConfig,
    default_max_errors,
    new_run_dir,
    probe,
    read_meta,
)
from llm_probe.scenarios import (
    ScenarioError,
    load_scenarios,
    scenario_hash,
    to_guidellm_jsonl,
)

_BUNDLED_SCENARIOS = files("llm_probe").joinpath("data", "coding.yaml")


def _bad_run_name(name: str) -> bool:
    """True when ``name`` is not a single safe directory name."""
    return not name.strip() or name in {".", ".."} or "/" in name or "\\" in name


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return _run(args)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-probe",
        description="Probe OpenAI-compatible inference servers with GuideLLM.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run one probe against a server.")
    run.add_argument("--url", required=True, help="OpenAI-compatible base URL.")
    run.add_argument("--run-name", required=True, help="Name for this run's artifacts directory.")
    run.add_argument(
        "--streams",
        type=int,
        default=DEFAULT_STREAMS,
        help=f"Concurrent streams (default: {DEFAULT_STREAMS}).",
    )
    run.add_argument(
        "--requests",
        type=int,
        default=DEFAULT_REQUESTS,
        help=f"Total requests (default: {DEFAULT_REQUESTS}).",
    )
    run.add_argument("--model", default=None, help="Model name override (default: the server's).")
    run.add_argument(
        "--pid",
        type=int,
        default=None,
        help="Sample resources of this PID's process tree during the run.",
    )
    run.add_argument("--api-key", default=None, help="API key (or set env LLM_PROBE_API_KEY).")
    run.add_argument(
        "--compare-with",
        default=None,
        metavar="PREV",
        help="Previous run name under the results dir; print a comparison table.",
    )
    run.add_argument(
        "--scenarios",
        type=Path,
        default=None,
        help="Scenarios YAML path (default: the coding.yaml bundled in the llm_probe package).",
    )
    run.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Where run artifacts land (default: ./results).",
    )
    run.add_argument(
        "--timeout",
        type=int,
        default=RUN_TIMEOUT_S,
        help=f"Subprocess timeout in seconds (default: {RUN_TIMEOUT_S}).",
    )
    run.add_argument(
        "--quiet",
        action="store_true",
        help="Skip the measuring proxy and per-request progress lines.",
    )
    return parser


def _check_names(args: argparse.Namespace) -> int:
    """Validate --run-name, --compare-with, and the numeric flags. 0 = ok."""
    if _bad_run_name(args.run_name):
        print(
            f"error: --run-name {args.run_name!r}: use a single directory name"
            ' (not empty, ".", "..", or containing "/")',
            file=sys.stderr,
        )
        return 2
    if args.compare_with is not None and _bad_run_name(args.compare_with):
        print(
            f"error: --compare-with {args.compare_with!r}: same rules as --run-name",
            file=sys.stderr,
        )
        return 2
    for flag, value in (
        ("--streams", args.streams),
        ("--requests", args.requests),
        ("--timeout", args.timeout),
    ):
        if value < 1:
            print(f"error: {flag} must be ≥ 1 (got {value})", file=sys.stderr)
            return 2
    return 0


def _check_pid(pid: int | None) -> int:
    """Validate --pid is alive *and* accessible. 0 = ok."""
    if pid is None:
        return 0
    try:
        # cpu_percent(None) also proves the process is *accessible*, not
        # just alive (other-user/root processes raise AccessDenied).
        psutil.Process(pid).cpu_percent(None)
    except psutil.NoSuchProcess:  # also covers ZombieProcess (a subclass)
        print(f"error: --pid {pid}: no such process", file=sys.stderr)
        return 2
    except psutil.AccessDenied:
        print(f"error: --pid {pid}: not accessible (permission denied?)", file=sys.stderr)
        return 2
    return 0


def _compare_target(args: argparse.Namespace) -> tuple[RunMeta, RunMetrics] | None:
    """Load the --compare-with baseline, or ``None`` (with an error printed).

    Validated before the probe runs so a bad target never burns a run.
    """
    if args.compare_with is None:
        return None
    prev_dir = args.results_dir / args.compare_with
    try:
        return (read_meta(prev_dir), extract_metrics(prev_dir / "benchmarks.json"))
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        print(f"error: --compare-with {args.compare_with!r}: {exc}", file=sys.stderr)
        return None


def _run(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("LLM_PROBE_API_KEY")
    if not api_key:
        print("error: no API key — pass --api-key or set LLM_PROBE_API_KEY", file=sys.stderr)
        return 2
    if _check_names(args):
        return 2
    if _check_pid(args.pid):
        return 2
    scenarios_path = args.scenarios if args.scenarios is not None else _BUNDLED_SCENARIOS
    try:
        scenarios = load_scenarios(scenarios_path)
    except (ScenarioError, OSError, yaml.YAMLError) as exc:
        print(f"error: scenarios: {exc}", file=sys.stderr)
        return 2
    prev: tuple[RunMeta, RunMetrics] | None = None
    if args.compare_with is not None:
        prev = _compare_target(args)
        if prev is None:
            return 2
    meta = RunMeta(
        run_name=args.run_name,
        url=args.url,
        streams=args.streams,
        requests=args.requests,
        model=args.model,
        scenario_hash=scenario_hash(scenarios),
        timestamp=datetime.now().isoformat(timespec="seconds"),
        failed=False,
        pid=args.pid,
    )
    try:
        run_dir = new_run_dir(args.results_dir, args.run_name)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        fh.write(api_key)
        key_path = Path(fh.name)
    try:
        cfg = RunConfig(
            url=args.url,
            api_key_file=key_path,
            model=args.model,
            streams=args.streams,
            requests=args.requests,
            max_errors=default_max_errors(args.requests),
            scenarios_jsonl=to_guidellm_jsonl(scenarios),
            run_dir=run_dir,
            timeout_s=args.timeout,
            quiet=args.quiet,
        )
        metrics = probe(cfg, meta)
        print((run_dir / "summary.md").read_text(encoding="utf-8"))
        if prev is not None:
            print(render_comparison(meta, metrics, prev[0], prev[1]))
        return 1 if meta.failed else 0
    finally:
        key_path.unlink(missing_ok=True)
