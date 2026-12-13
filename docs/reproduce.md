# Reproduce the experiments

## Environment

Use an Apple Silicon Mac with Metal and Python 3.12. The measured machine has an M3 Pro and 36 GiB memory. Allow about 3.1 GB for model files, a virtual environment, and at least 8 GiB available memory for FP32 experiments. Absolute performance depends on power mode, background load, and thermals. Run only one benchmark process at a time.

From the repository root:

```bash
UV_CACHE_DIR=.cache/uv uv venv --python 3.12 .venv
UV_CACHE_DIR=.cache/uv uv pip install --python .venv/bin/python -r requirements.lock
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/download_model.py
.venv/bin/python -m pytest -q
```

The first download requires network access. The model lock fixes the Hub commit and verifies every downloaded file against its SHA-256. No access token or remote inference service is required. Model weights stay in `models/target`, excluded from version control. The original model's license remains separate from the project's MIT license.

In a restricted agent sandbox, Metal and model downloads may require permission to execute outside the sandbox. A normal local terminal does not have that agent restriction. An unavailable GPU is an execution error, not a reason to report CPU timings as GPU results.

## Tiled verifier

See the [tiled verifier instructions](tiled-verifier.md) for a single request, optional full-checkpoint tests and the frozen BF16 and FP32 experiments with cache audits. Use a separate output directory for each precision.

## Run the original evaluation

Use fresh output directories: the runner refuses to overwrite an existing raw run.

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/benchmark.py \
  --split evaluation --repeats 3 --max-tokens 96 --output results/repro-bf16
.venv/bin/python scripts/summarize.py results/repro-bf16
.venv/bin/python scripts/verify_artifacts.py results/repro-bf16

HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/benchmark.py \
  --split evaluation --repeats 3 --max-tokens 96 --dtype float32 --output results/repro-fp32
.venv/bin/python scripts/summarize.py results/repro-fp32
.venv/bin/python scripts/verify_artifacts.py results/repro-fp32
```

**A benchmark exit code of 2 after `Completed; parity failures=...` means token parity failed.** Raw data are still written and should be summarized and inspected. An argument-parsing failure can also return 2, but does not print that completion line. Never silently remove failed rows. The audit checks that all requested rows exist; it reports parity failures as experimental findings rather than corrupt artifacts.

Use `--split calibration --repeats 1` for the two development prompts, `--max-tokens 256` to test longer outputs, or `--modes stock plain fixed8 adaptive` for a reduced ablation. Changing any setting defines a new experiment, not a reproduction of the published run. To regenerate the deterministic authored prompts, run `scripts/make_suite.py` using the virtual environment's Python.

## Isolate numerical effects

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/numerics.py \
  --output results/repro-numerics.json
```

This teacher-forced test clones the same cache, then compares a block forward with serial forward passes on the same tokens. It does not use speculative acceptance or rollback. The stored initial probe is `results/numerics.json`. Its logit comparisons evaluate arrays directly and do not rely on the benchmark timer.

## Inspect the evidence

Each full run contains:

- `metadata.json`: command, seed, device, versions, precision, model manifest, tokenized prompts, and source hashes.
- `raw.jsonl`: every timing, output token ID, output text, parity flag, first mismatch, memory peak, and round trace.
- `source/`: the exact source files, suite, and dependency/model locks copied before measurement.
- `summary.md`, `summary.json`, `per_prompt.csv`: derived summaries with all modes and prompts.
- `audit.json`: independent completeness, provenance, parity, and stock-repeat consistency checks.

For exact historical execution, copy the contents of a run's `source/` into a separate directory, create its virtual environment from its lock, download the pinned model, and execute its recorded command with a fresh output directory. Reports can be regenerated with the current summarizer from unchanged raw data.

The initial pilot preceded automatic source snapshots. Its raw timings and original source hashes are retained; reconstructed snapshots are supplied only when their SHA-256 exactly matches the recorded hash. Full evaluation runs capture snapshots automatically.

Timing results will vary. Reproduction means a fully specified comparable experiment, not identical wall-clock numbers. No paid resources, remote serving, or benchmark results from another machine are involved.

## Superseded timer experiment

The pilots and `results/exploratory/` used only default-stream synchronization. Their timings are superseded because MLX-LM generates on a dedicated stream. The final `results/bf16/` and `results/fp32/` explicitly wait for both streams. A regression test checks the generation-stream synchronization. Preserve the exploratory runs as provenance; do not combine their timings with final measurements.

## Rebuild the final comparison

After summarizing and auditing both completed precision runs:

```bash
.venv/bin/python scripts/compare_runs.py \
  --bf16 results/repro-bf16 --fp32 results/repro-fp32 \
  --output results/repro-comparison.md
```

This also checks that checkpoint files, runtime package versions, engine/policy sources, prompt tokens, and protocol settings match across the two runs. Cross-precision output comparisons deliberately use BF16 stock as the reference to expose differences hidden by same-precision parity.
