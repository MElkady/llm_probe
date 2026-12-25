# llm-probe

Probe OpenAI-compatible inference servers (vLLM, llama.cpp, Ollama, TGI, …) with
[GuideLLM](https://github.com/vllm-project/guidellm) using a curated set of
realistic coding-assistant scenarios. Each run measures TTFT (p50/p95), output
tokens/s, and request errors, samples the target's CPU/RSS/GPU while it runs,
and writes a self-contained artifacts directory you can compare against later.

"Stable" means the _server_ holds up — no crashes, no error bursts, no latency
drift between runs. Point llm-probe at the same scenarios before and after a
quant swap, a driver update, or a flag change, and diff the two.

## Quickstart

```bash
uv sync                          # Python 3.15, pulls GuideLLM + deps
uv sync --extra gpu              # adds nvidia-ml-py for GPU sampling (NVIDIA only)

export LLM_PROBE_API_KEY=your-key
uv run llm-probe run \
  --url http://localhost:1337/v1 \
  --run-name before-quant \
  --streams 4 --requests 36 \
  --pid $(pgrep -f vllm)         # optional: sample the server's resources
```

Then, after your change:

```bash
uv run llm-probe run --url http://localhost:1337/v1 --run-name after-quant \
  --compare-with before-quant
```

Exit codes: `0` success, `1` the run failed (nonzero GuideLLM exit, timeout, or
any errored request), `2` usage/config error (bad key, dead PID, unknown run).

## Flags

| Flag             | Default               | Meaning                                                                                  |
| ---------------- | --------------------- | ---------------------------------------------------------------------------------------- |
| `--url`          | (required)            | OpenAI-compatible base URL.                                                              |
| `--run-name`     | (required)            | Artifacts directory name under the results dir.                                          |
| `--streams`      | `1`                   | Concurrent streams.                                                                      |
| `--requests`     | `36`                  | Total requests; the scenario set is repeated to fill them.                               |
| `--model`        | server's              | Model name override.                                                                     |
| `--pid`          | —                     | Sample CPU/RSS/GPU of this PID's process tree during the run.                            |
| `--api-key`      | `$LLM_PROBE_API_KEY`  | API key; written to a temp file for GuideLLM, deleted after.                             |
| `--compare-with` | —                     | Previous run name; prints a side-by-side comparison table.                               |
| `--scenarios`    | bundled `coding.yaml` | Coding scenarios; the default ships inside the package, so runs work from any directory. |
| `--results-dir`  | `./results`           | Where run artifacts land.                                                                |
| `--timeout`      | `3600`                | Subprocess timeout in seconds (dead servers fail fast via errors, not this).             |
| `--quiet`        | off                   | Skip the measuring proxy and the per-request progress lines.                             |

## Live progress

While a run is in progress, one line per finished request goes to stderr:

```
[ 7/36] ttft 412 ms | 38.2 tok/s | in 512 | out 256 | ok
```

A local proxy (`src/llm_probe/proxy.py`) sits between GuideLLM and the server and times each
streamed response, adding one local hop to TTFT. Token counts come from the server's `usage`
field. When the server sends none, output is estimated from the chunk count (`out ~256`) and
input shows `?`. Failed requests end with `FAILED (<status or error>)`. Use `--quiet` to skip
the proxy.

GPU sampling needs the `gpu` extra (`uv sync --extra gpu`) **and** an NVIDIA GPU
with NVML — on Apple Silicon (or anywhere without `pynvml`), GPU columns degrade
to `n/a` and nothing else changes.

## Results layout

Each run writes `results/<run-name>/`:

```
results/before-quant/
├── benchmarks.json    # full GuideLLM report (the raw data)
├── benchmarks.html    # GuideLLM's visual report
├── meta.json          # run name, URL, streams/requests, model, scenario hash, failed flag, PID
├── summary.md         # human-readable summary (printed to stdout too)
└── resources.csv      # per-second samples: timestamp_iso,cpu_percent,rss_bytes,gpu_*
```

`resources.csv` exists only with `--pid`; the summary gains a Resources section
(mean/max CPU %, RSS, GPU) when sampling ran, plus a note if the process exited
early.

## `--compare-with`

`--compare-with PREV` reads `results/PREV/meta.json` + `benchmarks.json`,
extracts the same metrics from the current run, and prints a table of % changes
(TTFT p50/p95, tokens/s, wall time, request counts). If the two runs used
different scenario sets, the scenario hashes differ and the table gets a warning:

> ⚠ scenario sets differ (hash mismatch) — comparison is approximate

## Editing scenarios

The bundled scenarios (`src/llm_probe/data/coding.yaml`) hold twelve
coding-assistant tasks (generate, fix,
refactor, explain, SQL, regex, …). Each entry is `name`, optional `system`, and
`prompt`. Edit freely — names must be unique, prompts non-empty. Every run
records a sha256 of the scenario set in `meta.json`, so editing prompts changes
the hash and future comparisons against older runs will carry the warning above.

## Notes

- Metrics extraction reads GuideLLM's `benchmarks.json` directly (keys pinned
  against guidellm 0.9.0 in `src/llm_probe/report.py`).
- A run where _any_ request errored is marked failed even though GuideLLM exits
  `0` — error bursts are exactly what this probe is for.
- `max_errors` defaults to `max(5, requests // 4)` so a crashing server is
  caught early instead of burning all requests.
