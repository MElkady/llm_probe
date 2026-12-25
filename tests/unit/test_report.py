from __future__ import annotations

import json
from pathlib import Path

from llm_probe.report import (
    HASH_MISMATCH_LINE,
    RunMeta,
    RunMetrics,
    extract_metrics,
    pct_change,
    render_comparison,
    render_summary,
    render_table,
)

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "benchmarks_sample.json"


def _meta(name: str = "run-a", scenario_hash: str = "abc123", failed: bool = False) -> RunMeta:
    return RunMeta(
        run_name=name,
        url="http://x/v1",
        streams=4,
        requests=36,
        model=None,
        scenario_hash=scenario_hash,
        timestamp="2026-12-20T12:00:00+00:00",
        failed=failed,
        pid=None,
    )


def _metrics(
    ttft_p50: float | None = 120.0,
    ttft_p95: float | None = 340.0,
    otps: float | None = 42.5,
    wall: float | None = 12.5,
) -> RunMetrics:
    return RunMetrics(
        ttft_p50_ms=ttft_p50,
        ttft_p95_ms=ttft_p95,
        output_tokens_per_s_mean=otps,
        successful=2,
        errored=0,
        incomplete=0,
        wall_seconds=wall,
    )


def it_extracts_metrics_from_sample() -> None:
    metrics = extract_metrics(_FIXTURE)
    assert metrics.ttft_p50_ms == 120.0
    assert metrics.ttft_p95_ms == 340.0
    assert metrics.output_tokens_per_s_mean == 42.5
    assert metrics.successful == 2
    assert metrics.errored == 0
    assert metrics.incomplete == 0
    assert metrics.wall_seconds == 12.5


def it_survives_partial_metrics(tmp_path: Path) -> None:
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps({"benchmarks": [{"metrics": {}, "requests": {}}]}))
    metrics = extract_metrics(path)
    assert metrics.ttft_p50_ms is None
    assert metrics.ttft_p95_ms is None
    assert metrics.output_tokens_per_s_mean is None
    assert metrics.wall_seconds is None
    assert metrics.successful == 0

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"benchmarks": []}))
    assert extract_metrics(empty).ttft_p50_ms is None

    no_benchmarks = tmp_path / "none.json"
    no_benchmarks.write_text(json.dumps({}))
    assert extract_metrics(no_benchmarks).errored == 0


def it_renders_summary_with_failed_flag() -> None:
    ok = render_summary(_meta(failed=False), _metrics())
    assert "FAILED" not in ok
    assert "**Status:** OK" in ok
    assert "run-a" in ok
    assert "120.0" in ok

    failed = render_summary(_meta(name="crash", failed=True), _metrics())
    assert "**Status:** FAILED" in failed


def it_renders_comparison_with_pct_changes() -> None:
    prev_m = _metrics(ttft_p50=200.0, ttft_p95=400.0, otps=40.0, wall=20.0)
    cur_m = _metrics(ttft_p50=100.0, ttft_p95=340.0, otps=42.5, wall=12.5)
    out = render_comparison(_meta("run-b"), cur_m, _meta("run-a"), prev_m)
    assert "-50.0%" in out  # ttft p50 200 → 100
    assert "+6.2%" in out  # tokens/s 40 → 42.5
    assert "**run-a** → **run-b**" in out


def it_warns_on_scenario_hash_mismatch() -> None:
    same = render_comparison(
        _meta(scenario_hash="h1"), _metrics(), _meta(scenario_hash="h1"), _metrics()
    )
    assert HASH_MISMATCH_LINE not in same

    differ = render_comparison(
        _meta(scenario_hash="h2"), _metrics(), _meta(scenario_hash="h1"), _metrics()
    )
    assert HASH_MISMATCH_LINE in differ
    assert "scenario sets differ (hash mismatch)" in differ


def it_pct_change_is_na_on_none() -> None:
    assert pct_change(None, 1.0) == "n/a"
    assert pct_change(1.0, None) == "n/a"
    assert pct_change(None, None) == "n/a"
    assert pct_change(1.0, 0.0) == "n/a"
    assert pct_change(1.0, 1.0) == "+0.0%"
    assert pct_change(11.23, 10.0) == "+12.3%"
    assert pct_change(100.0, 200.0) == "-50.0%"


def it_render_table_aligns_columns() -> None:
    lines = render_table(
        ["Metric", "Value"], [["TTFT p50 (ms)", "0.7"], ["Wall time (s)", "120.5"]]
    )
    assert lines == [
        "| Metric        | Value |",
        "| ------------- | ----: |",
        "| TTFT p50 (ms) |   0.7 |",
        "| Wall time (s) | 120.5 |",
    ]


def it_summary_and_comparison_tables_have_equal_width_rows() -> None:
    summary = render_summary(_meta(), _metrics()).splitlines()
    comparison = render_comparison(_meta("b"), _metrics(), _meta("a"), _metrics()).splitlines()
    for text in (summary, comparison):
        rows = [ln for ln in text if ln.startswith("|")]
        assert len(rows) > 2
        assert len({len(r) for r in rows}) == 1
