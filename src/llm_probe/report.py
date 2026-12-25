"""Extract ``RunMetrics`` from GuideLLM's ``benchmarks.json``; render markdown.

Exact JSON key paths (Step 1) — pinned against the *installed* guidellm 0.9.0 and
verified by a real ``guidellm run`` against a throwaway SSE server (2026-12-20):

    benchmarks.json                              # schemas/report.py: GenerativeBenchmarksReport
    └─ "benchmarks": [ {...}, ... ]             #   .benchmarks
       └─ [0]                                    # schemas/benchmark.py: GenerativeBenchmark
          ├─ "metrics"                           #   .metrics (GenerativeMetrics)
          │  ├─ "time_to_first_token_ms"         #   StatusDistributionSummary per status:
          │  │  ├─ "successful"                  #     "successful"|"errored"|"incomplete"|"total"
          │  │  │  ├─ "count"                    #     0 ⇒ percentiles are meaningless zeros
          │  │  │  └─ "percentiles"."p50"/"p95"  #     keys p001…p999; p50/p95 confirmed present
          │  └─ "output_tokens_per_second"
          │     └─ "successful"."mean"
          ├─ "requests"                          # dict of *lists* of request stats;
          │  ├─ "successful" / "errored"         #   "total" may be null when empty,
          │  └─ "incomplete"                     #   counts = len(value or [])
          ├─ "duration"                          # seconds (computed field, in the dump)
          └─ "start_time" / "end_time"           # epoch seconds (fallback for duration)

Ruling (pre-flight): ``RunMeta`` is non-frozen so ``probe`` can set ``meta.failed``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HASH_MISMATCH_LINE = "> ⚠ scenario sets differ (hash mismatch) — comparison is approximate"


@dataclass(frozen=True)
class RunMetrics:
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    output_tokens_per_s_mean: float | None
    successful: int
    errored: int
    incomplete: int
    wall_seconds: float | None


@dataclass
class RunMeta:
    run_name: str
    url: str
    streams: int
    requests: int
    model: str | None
    scenario_hash: str
    timestamp: str
    failed: bool
    pid: int | None


def extract_metrics(benchmarks_json: Path) -> RunMetrics:
    data = json.loads(benchmarks_json.read_text(encoding="utf-8"))
    benchmarks = data.get("benchmarks") or []
    bench = benchmarks[0] if benchmarks else {}
    metrics = bench.get("metrics") or {}
    requests = bench.get("requests") or {}
    ttft = _summary(metrics.get("time_to_first_token_ms"), "successful")
    throughput = _summary(metrics.get("output_tokens_per_second"), "successful")
    return RunMetrics(
        ttft_p50_ms=_percentile(ttft, "p50"),
        ttft_p95_ms=_percentile(ttft, "p95"),
        output_tokens_per_s_mean=_mean(throughput),
        successful=_count(requests, "successful"),
        errored=_count(requests, "errored"),
        incomplete=_count(requests, "incomplete"),
        wall_seconds=_wall_seconds(bench),
    )


def render_summary(meta: RunMeta, metrics: RunMetrics) -> str:
    status = "FAILED" if meta.failed else "OK"
    lines = [
        f"# Run: {meta.run_name}",
        "",
        f"- **Server:** {meta.url}",
        f"- **Model:** {meta.model or '(server default)'}",
        f"- **Streams:** {meta.streams} • **Requests:** {meta.requests}",
        f"- **Scenario hash:** `{meta.scenario_hash}`",
        f"- **Timestamp:** {meta.timestamp}",
        f"- **Status:** {status}",
        "",
        *render_table(
            ["Metric", "Value"],
            [
                ["TTFT p50 (ms)", _fmt(metrics.ttft_p50_ms)],
                ["TTFT p95 (ms)", _fmt(metrics.ttft_p95_ms)],
                ["Output tokens/s (mean)", _fmt(metrics.output_tokens_per_s_mean)],
                ["Successful", str(metrics.successful)],
                ["Errored", str(metrics.errored)],
                ["Incomplete", str(metrics.incomplete)],
                ["Wall time (s)", _fmt(metrics.wall_seconds)],
            ],
        ),
        "",
    ]
    return "\n".join(lines)


def render_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Markdown table padded so columns line up in a terminal.

    First column is left-aligned, the rest right-aligned (they hold numbers).
    """
    widths = [max(3, *(len(r[i]) for r in [header, *rows])) for i in range(len(header))]

    def row(cells: list[str]) -> str:
        padded = [c.ljust(widths[0]) if i == 0 else c.rjust(widths[i]) for i, c in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    rule = ["-" * widths[0]] + ["-" * (w - 1) + ":" for w in widths[1:]]
    return [row(header), "| " + " | ".join(rule) + " |", *(row(r) for r in rows)]


def render_comparison(current: RunMeta, cur: RunMetrics, prev: RunMeta, prev_m: RunMetrics) -> str:
    rows = [
        ("TTFT p50 (ms)", prev_m.ttft_p50_ms, cur.ttft_p50_ms),
        ("TTFT p95 (ms)", prev_m.ttft_p95_ms, cur.ttft_p95_ms),
        ("Output tokens/s (mean)", prev_m.output_tokens_per_s_mean, cur.output_tokens_per_s_mean),
        ("Wall time (s)", prev_m.wall_seconds, cur.wall_seconds),
        ("Successful", float(prev_m.successful), float(cur.successful)),
        ("Errored", float(prev_m.errored), float(cur.errored)),
        ("Incomplete", float(prev_m.incomplete), float(cur.incomplete)),
    ]
    lines = [
        "## Comparison",
        "",
        f"**{prev.run_name}** → **{current.run_name}**",
        "",
        *render_table(
            ["Metric", "Previous", "Current", "Change"],
            [[label, _fmt(b), _fmt(a), pct_change(a, b)] for label, b, a in rows],
        ),
    ]
    if current.scenario_hash != prev.scenario_hash:
        lines += ["", HASH_MISMATCH_LINE]
    lines.append("")
    return "\n".join(lines)


def pct_change(cur: float | None, prev: float | None) -> str:
    # "n/a" when either side is missing or the baseline is zero (undefined change).
    if cur is None or prev is None or prev == 0:
        return "n/a"
    return f"{(cur - prev) / prev * 100:+.1f}%"


def _summary(block: Any, status: str) -> dict[str, Any] | None:
    if not isinstance(block, dict):
        return None
    sub = block.get(status)
    return sub if isinstance(sub, dict) else None


def _percentile(summary: dict[str, Any] | None, key: str) -> float | None:
    if summary is None or not summary.get("count"):
        return None
    percentiles = summary.get("percentiles")
    if not isinstance(percentiles, dict):
        return None
    value = percentiles.get(key)
    return float(value) if isinstance(value, int | float) else None


def _mean(summary: dict[str, Any] | None) -> float | None:
    if summary is None or not summary.get("count"):
        return None
    value = summary.get("mean")
    return float(value) if isinstance(value, int | float) else None


def _count(requests: dict[str, Any], status: str) -> int:
    value = requests.get(status)
    return len(value) if isinstance(value, list) else 0


def _wall_seconds(bench: dict[str, Any]) -> float | None:
    duration = bench.get("duration")
    if isinstance(duration, int | float):
        return float(duration)
    start, end = bench.get("start_time"), bench.get("end_time")
    if isinstance(start, int | float) and isinstance(end, int | float):
        return float(end) - float(start)
    return None


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"
