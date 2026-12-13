# SpecDecode Lab

### Greedy speculative decoding on Apple Silicon

The `reuse_tiled` verifier combines prompt lookup, reverified predictions from discarded branches and a Metal kernel that shares weight reads. On the M3 Pro it reduced full-request time by **40.6% in native BF16** and **42.8% in FP32** across 24 new prompts with Qwen2.5-1.5B-Instruct. The reference is stock MLX-LM in the same precision.

| Precision | Stock tokens/s | Tiled reuse tokens/s | Speed ratio [95% interval] | Matching sequences | K/V differences / audited blocks |
|---|---:|---:|---:|---:|---:|
| Native BF16 | 36.48 | **61.43** | **1.684× [1.427, 2.094]** | 72/72 | 0/4,665 |
| FP32 | 19.17 | **33.49** | **1.747× [1.484, 2.163]** | 48/48 | 0/3,038 |

Warm, batch-one, greedy requests on one device. In BF16, copying improved by 7.990×, reasoning by 1.420× and open writing by 1.102×. Excluding copying gives 1.499× overall. The intervals resample prompt IDs. At 192 output tokens, 21 BF16 and 12 FP32 runs stopped at the cap, so those comparisons cover the observed prefix. [Results and controls](results/tiled-02/README.md) · [Metal implementation and reproduction](docs/tiled-verifier.md) · [Frozen protocol](benchmarks/tiled-02.lock.json).

With the [pinned environment and model](docs/reproduce.md) installed locally, run a checked generation with

```bash
.venv/bin/python scripts/decode.py --check "Explain why leaves change color in autumn."
```

Omit `--check` to skip the second, stock generation. For warm measurements keep the model loaded and use the paired runner. The first call may include Metal compilation.

## Historical V2 study

### When does prompt-lookup speculative decoding actually pay off?

An empirical ML systems study on Apple Silicon · Qwen2.5-1.5B-Instruct · MLX-LM · greedy decoding

> **Abstract.** Prompt lookup proposes token sequences already present in the input or generated context; a target model verifies several proposals in one forward pass. We implemented a greedy verifier with cache rollback and compared a fixed lookup length, a cost-aware online controller, and an acceptance heuristic against stock MLX-LM. On a held-out, public-data-derived evaluation suite, fixed-8 achieves **29.51 tokens/s versus 19.18** for stock (**1.539×**); the controller achieves **29.05 tokens/s** (**1.515×**). Each speculative method matches the stock token IDs in **60/60 same-precision FP32 runs**. The predeclared test of controller superiority over fixed-8 fails: their throughput ratio is **0.984×**, with a paired hierarchical 95% bootstrap interval of **[0.952, 1.011]**. The gain is concentrated in reusable text, and observed parity does not establish universal numerical equivalence.

![FP32 fixed-8 versus stock by workload: category ratios range from 3.31× for code editing to 1.08× for open generation; hollow dots show the two prompts in each category](docs/figures/fp32-workloads.svg)

*Figure 1 — FP32 fixed-8 versus stock on 12 held-out prompts × 5 repeats. Category ratios divide summed per-prompt median full-request times; hollow endpoints are the two individual prompt ratios (code editing: 2.15× and 4.76×). The aggregate 1.539× is context for this workload mix, not a per-task prediction. All 60 paired blocks, including 13 flagged blocks, remain in the primary analysis. Token IDs match for all observed prefixes; 15/60 runs per method end at the generation cap. [Per-prompt data](results/v2/evaluation/per_prompt.csv) · [Raw summary](results/v2/evaluation/summary.md).*

## Research question and hypothesis

Autoregressive generation normally invokes the target for each next token. If upcoming text repeats a passage already seen, prompt lookup can cheaply propose several tokens and ask the same target to verify them together. A long proposal can save target invocations when accepted and waste verification work when reuse is low. We ask two distinct questions:

1. **Does prompt lookup reduce full generation time on this workload mixture while preserving observed tokens?**
2. **Does an online cost controller improve on a simpler fixed proposal length?**

The experiment is a local latency study, not a production serving or task-accuracy benchmark. Prompt lookup and adaptive draft lengths are prior art; the contribution here is an auditable MLX implementation and a comparison that retains negative cases. [Design and cache invariant](docs/design.md) · [Related work](docs/related-work.md).

## Method

The target is the pinned original **Qwen2.5-1.5B-Instruct** checkpoint, loaded with its original weight values into **FP32** computation. Greedy generation runs at batch size one on an Apple **M3 Pro, 36 GiB**. The reference is the installed stock `mlx_lm.generate.generate_step`, including its asynchronous behavior. The custom engine finds previously observed token spans, verifies proposals with the target, commits the matching prefix and the target correction or bonus token, and trims uncommitted KV-cache positions. It does not train, quantize, or replace the target.

| Evaluated method | Decision rule |
|---|---|
| Stock MLX-LM | Library generator; reference token sequence and timing |
| Fixed-8 lookup | Propose up to eight reusable tokens at each eligible step |
| Cost-adaptive lookup | Estimate committed tokens per observed round second for lengths 2, 4, and 8; use ordinary steps and recovery probes when speculation looks unprofitable |
| Acceptance heuristic | Choose proposals using acceptance behavior without the same measured-cost objective |

Development and evaluation use disjoint source IDs from pinned Dolly and HumanEval records, adapted into extraction, summarization, open generation, code editing, and requests that switch between high- and low-reuse sections. **Six development prompts** select the fixed length and controller variant; **twelve evaluation prompts** are held out. These are diagnostic requests, **not official Dolly or HumanEval scores**. [Dataset attribution](benchmarks/v2/NOTICE.md) · [Frozen selection](benchmarks/v2/selection.lock.json) · [Full V2 protocol](docs/v2-protocol.md).

Each evaluation prompt is run five times with balanced method order and per-prompt warmups. Timing includes prefill, generation, and synchronization of both MLX streams; it excludes model loading, tokenization, telemetry, readiness waits, and cooldown. Ordinary requests allow up to 256 output tokens and phase-switch requests up to 512. The runner records full output token IDs, elapsed time, round traces, provenance, power and thermal observations, and stock timing sentinels. Thirteen of 60 paired blocks are flagged for sentinel drift or a post-trial host gate; they are retained, with a 47-block clean sensitivity analysis. The machine was not exclusively reserved from background GPU work. [Protocol audit](results/v2/evaluation/protocol-audit.json).

The primary throughput is the **sum of per-prompt median generated-token counts divided by the sum of per-prompt median full request seconds**. Ratios compare modes on the same prompts; 95% intervals use 2,000 paired hierarchical bootstrap draws over prompts and repeats. These intervals describe this small suite and measurement procedure, not a population-wide guarantee.

## Results

| Method | Aggregate tokens/s | Paired speed ratio vs stock [95% interval] | Exact FP32 parity |
|---|---:|---:|---:|
| Stock MLX-LM | 19.18 | 1.000× [1.000, 1.000] | Reference |
| Fixed-8 lookup | **29.51** | **1.539× [1.309, 2.005]** | 60/60 |
| Cost-adaptive lookup | 29.05 | 1.515× [1.290, 1.954] | 60/60 |
| Acceptance heuristic | 28.07 | 1.464× [1.262, 1.906] | 60/60 |

The fixed proposal is faster in the aggregate point estimate. The adaptive/fixed-8 throughput ratio is **0.984× [0.952, 1.011]** (47 clean blocks: **0.984× [0.949, 1.008]**). Since neither interval lies entirely above one, **the predeclared adaptive-superiority criterion is not met**. The data also do not establish a clear difference between these two methods. All speculative outputs match the same-precision stock token IDs for the measured runs. Three prompts hit their length cap, so 15 runs per method establish parity only through that prefix. [Statistical report](results/v2/evaluation/summary.md) · [Findings](docs/v2-findings.md).

### What adaptation changes

The controller verifies **10,627 proposed tokens**, versus **12,510** for fixed-8, and accepts **4,847**, versus **5,040**. It chooses **469 cooldown rounds** and adapts to requested low-reuse passages, but fewer proposals alone do not prove a latency gain. Its measured lookup plus controller bookkeeping totals about **0.154 s** across 60 runs. Exploration and probe rounds take **11.45 s** in total, but these whole rounds can emit useful tokens and should not be called wasted time. The COPY/ORIGINAL counts are internal round diagnostics, reported separately in the [phase analysis](results/v2/evaluation/phase_summary.md) and [findings](docs/v2-findings.md).

![FP32 adaptive versus fixed-8 full-request throughput ratio 0.984× with a paired 95% interval from 0.952 to 1.011; the interval crosses the 1× reference](docs/figures/fp32-controller.svg)

*Figure 2 — FP32 adaptive/fixed-8 full-request throughput, 12 prompts × 5 repeats. The point is 0.984× and the 95% paired hierarchical bootstrap interval is [0.952, 1.011]; 1× denotes equal throughput. All 60 paired blocks remain in the primary analysis. The interval does not meet the predeclared superiority criterion and does not establish equivalence. [Statistical report](results/v2/evaluation/summary.md).*

## Correctness boundary and limitations

**Original engineering goal.** Build a native-BF16 parallel verifier with the same observed tokens **and committed cache state** as serial stock, plus a measured end-to-end speedup against native BF16 stock. [The BF16 implementation roadmap](docs/verification-and-bf16.md) begins with paired width profiling, aligned greedy normalization, and a serial shadow reference that exposes the first numerical disagreement. The archived V2 performance and parity numbers above belong to their captured **earlier engine**; the newer exploratory BF16 runs are described separately below. Its frozen evaluation selection lock rejects the changed engine hash as intended.

The development history below predates the [tiled verifier results](results/tiled-02/README.md). The shadow trace records the actual proposals, and the Qwen2 layer tracer can replay the earliest live BF16 cache or token-decision divergence from a paired benchmark. This gives a concrete failing case for a numerical fix. Broad native-BF16 parallel parity and an end-to-end speedup remain unproven; the shadow path executes serial verification and is an investigative control.

A [new local BF16 counterexample](docs/bf16-live-probe.md) identifies drift beginning at the first Qwen2 layer, before any immediate token-decision disagreement. The experimental `fixed8_stable` mode schedules one-token-shaped computations across each layer; its paired `fixed8_stable_shadow` mode checks both predictions and committed cache.

The subsequent local Metal run found 10/10 token parity and 0/125 audited K/V differences for `fixed8_stable`, but it was slower than BF16 stock (37.173 s versus 26.155 s summed across ten requests). [Run details and limitations](docs/bf16-live-probe.md).

The Q/K/V batching experiment failed the cache gate (118/125 differences) and output parity (8/10), while remaining slower than stock. The `fixed8_wavefront` candidate preserves one-token projections and consolidates layer-local KV writes.

The initial wavefront run passed 10/10 token and 125/125 cache checks, but was slower than stock (32.945 s versus 25.009 s across ten requests). [The four-run BF16 campaign](docs/bf16-campaign.md) shows that the median width-8 wavefront step cost 186.6 ms, above a rough 127.7 ms break-even threshold. It established a correctness boundary and motivated the subsequent Metal kernel work.

An experimental multi-token Metal GEMV now reproduces the one-token BF16 reduction for each proposal while processing gate, up and down MLP projections together per layer. Its first full paired run observed **10/10 identical outputs, 0/125 committed K/V differences**, and **21.948 s versus 26.657 s** for stock BF16 across ten requests (**1.214×** aggregate time advantage). Width-8 verification median was 92.6 ms. This exploratory result uses previously inspected prompts; the repeated run below checks timing stability. [Implementation and raw-run details](docs/bf16-live-probe.md).

Two additional paired repeats reproduced the gain: **1.204× and 1.228×** aggregate time ratios versus stock, **20/20** matching full outputs and **0/250** audited committed-cache differences. The width-8 median was 93.1 ms across 226 rounds. Gains were strongest on copy/extract/edit; open and most reasoning prompts remained slower. This is measured parity and acceleration for the pinned model and inspected suite, with independent cases still needed to test generalization. [Repeated BF16 evidence](docs/bf16-live-probe.md).

The [frozen independent prompt check](docs/bf16-holdout-protocol.md) adds twelve new prompts not used to tune the kernel. Across two repeats, it found **24/24** matching observed token sequences and **0/238** audited committed-cache differences. Ten requests reached EOS; fourteen stopped at the 96-token cap, so their parity is established only through that prefix. The aggregate time ratio was **1.047×** (53.435 s stock, 51.026 s candidate), with **1.056×** and **1.039×** in the two repeats. This passes the predeclared observed parity and aggregate speed gates, but the gain is small and varies sharply by category: copying improved by about 2×, while reasoning was slower (0.779×). A prompt-cluster bootstrap 95% interval of **[0.896, 1.270]** includes no speedup, so broad performance superiority remains unproven. The previous ten-case suite is preserved as `benchmarks/prompts-before-holdout.jsonl` for reproduction.

![Native BF16 Metal verifier versus stock on twelve new prompts: overall time ratio 1.047× with 95% prompt-cluster interval 0.896–1.270; copy 2.022× and reasoning 0.779×; 24/24 observed token sequences and 0/238 audited K/V differences](docs/figures/bf16-holdout.svg)

*Figure 3 — Native BF16 stock/Metal-verifier full-request time on 12 new holdout prompts × 2 repeats; each category combines its prompt requests by summed times. The 1.047× aggregate interval [0.896, 1.270] resamples prompt IDs while keeping their repeats together. Copy (2 prompts) reaches 2.022×, while reasoning (2 prompts) is 0.779×. All 24 observed candidate token sequences match paired stock: 10 finish at EOS, and 14 match through the 96-token cap. Across 238 audited proposed blocks, newly committed K/V positions show zero differences. The earlier ~1.2× inspected-prompt results are separate and are not pooled. [Protocol, raw-row hashes and limitations](docs/bf16-holdout-protocol.md).*

For further Mac GPU experiments, the [one-time local worker](docs/gpu-worker.md) runs only bounded, allowlisted BF16 benchmarks queued in the project. It lets the agent iterate on code and inspect results while Metal remains unavailable to the sandboxed process.

The verifier's greedy accept/rollback logic has an exact-token oracle test, and the final V2 evaluation has **28 passing tests** and no observed same-precision parity failures. That empirical result is deliberately narrower than a universal lossless claim. Different forward-pass shapes can change finite-precision arithmetic and target argmax decisions. In the earlier native **BF16** experiment, the adaptive method matches stock in **27/30** runs; an isolated numerical probe shows BF16 block-versus-serial argmax divergence. FP32 widens the original BF16 weight values but changes arithmetic and can produce different outputs from native BF16 stock. [BF16 evidence](docs/bf16-findings.md) · [Numerical probe](results/numerics.json).

This study does not measure semantic answer quality, sampling, concurrency, energy, other models or devices, or sustained serving. Even on this suite, individual paired slowdowns occur. V1 and V2 aggregate rates must not be compared directly: their workloads, caps, and protocols differ. [Historical V1 comparison](results/comparison.md) · [Superseded timing runs](results/exploratory/README.md).

## Reproduce and inspect

The benchmark needs an Apple Silicon Mac with Metal, Python 3.12, `uv`, and enough memory for FP32. The model revision, dependency versions, suite, selection, and captured source are pinned. The following evaluation command belongs to the **historical source snapshot** and will reject the modified root engine; use `results/v2/evaluation/source/` in an isolated checkout for exact reproduction. From that checkout's root:

```bash
UV_CACHE_DIR=.cache/uv uv venv --python 3.12 .venv
UV_CACHE_DIR=.cache/uv uv pip install --python .venv/bin/python -r requirements.lock
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/download_model.py
.venv/bin/python -m pytest -q

HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/benchmark_v2.py \
  --split evaluation --output results/v2/repro-evaluation
.venv/bin/python scripts/report_v2.py results/v2/repro-evaluation
.venv/bin/python scripts/verify_artifacts.py results/v2/repro-evaluation
.venv/bin/python scripts/audit_v2.py results/v2/repro-evaluation
.venv/bin/python scripts/phase_analysis_v2.py results/v2/repro-evaluation
```

Use a **new output directory** for each run. The evaluator checks the frozen source/configuration hashes and refuses to overwrite an existing run. Run only one GPU benchmark at a time. For a fresh development selection and all host-gate details, follow [the complete V2 reproduction protocol](docs/v2-protocol.md). The measured evidence is in [raw.jsonl](results/v2/evaluation/raw.jsonl), with [completeness and provenance audit](results/v2/evaluation/audit.json).

The SVG and PNG figures are generated from the frozen FP32 summary, per-prompt and raw artifacts and a [compact BF16 plotting artifact](results/figure-data/bf16-holdout.json) extracted from the original holdout and inspected-prompt GPU logs. Its recorded hashes are checked against the originals when they are present. The script also checks the BF16 suite and source hashes; it needs no GPU or model load. Matplotlib is a **documentation-only** dependency and is absent from the pinned inference environment. To rebuild them in a separate plotting environment:

```bash
python3 -m venv .cache/plot-venv
.cache/plot-venv/bin/python -m pip install matplotlib
MPLCONFIGDIR=.cache/matplotlib .cache/plot-venv/bin/python scripts/plot_v2.py
```

When the original ignored GPU logs are available, `MPLCONFIGDIR=.cache/matplotlib .cache/plot-venv/bin/python scripts/plot_v2.py --refresh-data` regenerates the compact BF16 input before plotting. A fresh checkout needs only the committed compact artifact.

The figures use dot ranges and direct labels inspired by [Machine Learning Plus's visualization gallery](https://machinelearningplus.com/plots/top-50-matplotlib-visualizations-the-master-plots-python/). The gallery supplies visual ideas, not experimental data.

## Project map

| Path | Role |
|---|---|
| [`specdecode/`](specdecode/) | Lookup policy, verifier, cache rollback, telemetry |
| [`scripts/decode.py`](scripts/decode.py) | Local single-request generation with optional stock check |
| [`scripts/benchmark.py`](scripts/benchmark.py) | Paired BF16 or FP32 benchmark with optional rotating order |
| [`scripts/report_tiled.py`](scripts/report_tiled.py) | Tiled timing, parity and proposal-schedule audit |
| [`scripts/benchmark_v2.py`](scripts/benchmark_v2.py) | Paired, host-aware V2 runner |
| [`scripts/report_v2.py`](scripts/report_v2.py) | Summary statistics and bootstrap intervals |
| [`scripts/plot_v2.py`](scripts/plot_v2.py) | Rebuild publication figures from results |
| [`benchmarks/v2/`](benchmarks/v2/) | Public-source manifest, protocol, frozen selection |
| [`results/v2/evaluation/`](results/v2/evaluation/) | Raw measurements, snapshots, audit, derived reports |
| [`docs/v2-findings.md`](docs/v2-findings.md) | Detailed interpretation and caveats |

Project code is MIT-licensed. Model weights and dependencies retain their respective licenses. MLX-LM supplies the stock baseline and KV-cache primitives.
