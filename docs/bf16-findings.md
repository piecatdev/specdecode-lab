# BF16 findings: a speedup is not enough

Measured on the local M3 Pro, with the original pinned Qwen2.5-1.5B-Instruct checkpoint, three repeats, ten authored evaluation prompts, and a 96-token cap. Full protocol and limitations are in [design.md](design.md).

## Evidence

| Evidence | Artifact | Observation |
|---|---|---|
| E1 | [Raw BF16 runs](../results/bf16/raw.jsonl) | 180 measurements; all six methods, ten prompts, three repeats |
| E2 | [Independent audit](../results/bf16/audit.json) | Complete rows and matching source snapshots; 21 parity failures across speculative modes; stock repeats stable |
| E3 | [Numerical probe](../results/numerics.json) | From identical starting caches, BF16 block widths 4 and 8 change an argmax relative to serial forward passes |
| E4 | [Per-prompt medians](../results/bf16/per_prompt.csv) | Large wins on reuse tasks coexist with open-ended slowdowns |

## Findings

The stock baseline aggregates to **32.67 tokens/s**, versus **55.48** for adaptive lookup and **59.78** for fixed length 8. Those aggregate speed ratios are **not valid claims of behavior-preserving acceleration**, because adaptive passes exact parity in 27/30 runs and fixed-8 in 24/30. The same issue affects fixed-2 and fixed-4. Evidence: E1, E2.

The custom serial loop matches stock in 30/30 runs, at **32.03 tokens/s**, roughly 2.0% lower aggregate throughput. The stock implementation is therefore a meaningful baseline: the custom loop is not faster merely by avoiding its API. Evidence: E1, E2.

On the six copying, editing, and extraction prompts, adaptive lookup matches all measured token sequences and has per-prompt median speed ratios of **2.61x–3.72x**. Fixed-8 also matches those sequences and is faster, at **3.07x–4.84x**. This supports a workload-specific first result, not a universal losslessness claim. The same six workloads and output limit appear explicitly in the suite; these are not public benchmark scores. Evidence: E4.

Open-ended and reasoning workloads do not show consistent large benefits. For example, adaptive `reason_0` has median throughput **0.997x** stock, while `open_1` is **1.011x**; these near-unity differences are smaller than the observed timing variability. On the first paired `open_1` repetition, adaptive runs at 33.78 tokens/s versus stock at 40.59, despite exact token parity. This single-run regression is not evidence of a stable 17% algorithmic penalty: uncontrolled machine-state drift is a confounder. It does show why a no-regression guarantee cannot be inferred. Evidence: E1, E4.

The corrected timer waits for both MLX streams. Earlier default-stream-only timing data are retained under `results/exploratory/` and excluded from these numbers.

The policy does not demonstrate a performance advantage over fixed-8 on this suite. It has better aggregate parity coverage here, but it does not ensure parity, and a timing-driven policy is not a numerical correctness mechanism. Evidence: E1, E2, E4.

## Mechanism and next experiment

E3 isolates block shape from speculative acceptance and rollback: serial and block forward passes see the same inputs and start from identical caches. BF16 maximum absolute logit differences reach 1.4375 in this probe; FP32 differences stay below 0.000062 and do not change the probed argmax decisions. This establishes that numerical shape dependence exists independently of the custom acceptance logic. It does not prove that every end-to-end mismatch has one exclusive cause.

The engineering path is therefore: preserve the BF16 evidence, test FP32 against an FP32 stock baseline, and separately compare practical absolute throughput with native BF16. FP32 uses exactly widened original weight values but costs memory bandwidth and can generate a different answer from BF16. It is an experiment in numerical stability, not a free performance improvement.
