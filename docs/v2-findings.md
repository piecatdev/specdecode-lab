# V2 findings: lookup helps; adaptive superiority is unproven

The three planned improvements are complete: host-aware measurement, a public-data-derived development/evaluation split, and a frozen comparison against static lengths and an acceptance heuristic. This experiment used the same M3 Pro, original Qwen2.5-1.5B-Instruct weight values, FP32 computation, greedy decoding, and batch size one.

## Measurement reliability

The final evaluation completed **240 measured generations**: twelve evaluation prompts, five repeats, four methods. Development contributed another 96 measurements on six separate prompts. Timed runs exclude loading, tokenization, telemetry, readiness waits, and cooldown; they include prompt prefill and synchronization of both MLX streams.

All evaluation trials started on AC power with nominal thermal state, low-power mode disabled, and the prescribed CPU-load gate satisfied. Thermal state remained nominal in all 240 post-trial snapshots. The runner waited when prerequisites were not met; it did not kill other applications or change persistent power settings.

**47/60 paired blocks** passed the stability checks. Twelve had more than 10% sentinel drift; two had a post-trial host-gate failure, with one overlap, giving thirteen flagged blocks. No sentinel token sequence changed. All blocks remain in the primary result. Unmeasured background GPU activity and residual timing variation mean this was not an exclusively reserved machine.

The clean-block sensitivity retains all twelve prompts and gives nearly the same conclusion: fixed-8 is 1.542x stock and adaptive is 1.517x. The controls improve auditability; they do not prove that all environmental confounding has been eliminated.

## Public workloads and correctness

The suite adapts pinned Dolly records and HumanEval canonical solutions into extraction, summarization, open generation, code editing, and requests that alternate low- and high-reuse sections. Source IDs are disjoint between development and evaluation. These are **not official HumanEval or Dolly task-accuracy scores**. Dataset code is never executed.

Outputs range from **14 to 512 tokens**. Ordinary caps are 256 and phase caps are 512, with EOS respected. Three prompts hit their cap, giving fifteen capped runs per method; the other nine finish at EOS. Equality for capped runs concerns the generated prefix, not unlimited continuation.

All speculative methods match stock token-for-token in **60/60 evaluation runs each**; stock and every candidate also repeat consistently. The initial phase prompt was revised using development-only preflights before evaluation. All four final evaluation phase prompts pass the operational lexical-contrast check across five repeats. One phase prompt paraphrases its COPY section and fails strict exact-copy instruction compliance; it still has high source overlap, while its ORIGINAL section has low overlap. The report retains both checks.

## Frozen adaptive-policy comparison

The rule selected fixed length **8** and the **original adaptive controller** using development data only. Evaluation verifies the locked protocol, suite, engine, policy, telemetry, and runner hashes before running. The conservative controller was not selected; no tuning occurred on evaluation results.

| Method | Aggregate tokens/s | Speed ratio vs stock | Exact parity |
|---|---:|---:|---:|
| Stock MLX-LM | 19.18 | 1.000x | Reference |
| Fixed-8 lookup | 29.51 | 1.539x | 60/60 |
| Cost-adaptive lookup | 29.05 | 1.515x | 60/60 |
| Acceptance-only heuristic | 28.07 | 1.464x | 60/60 |

Rates divide sums of per-prompt median token counts by sums of median generation times. The adaptive/fixed-8 ratio is **0.984x**, with a paired hierarchical 95% bootstrap interval of **[0.952, 1.011]**. On clean blocks it is **0.984x [0.949, 1.008]**. The predeclared criterion for adaptive superiority is **not met**. Fixed-8 has the higher point estimate, but this comparison does not establish a statistically clear difference between the two methods.

The benefits vary sharply by workload. Fixed-8 has per-prompt median gains of **2.15x and 4.76x** on code edits, versus only **1.03x and 1.11x** on open generation. The adaptive policy is about **12% below fixed-8** on the two short extraction prompts. In individual paired runs, fixed-8, adaptive, and the heuristic are slower than stock in 1, 2, and 1 cases respectively. These noisy single-run regressions are not population-level penalties, but they prevent a no-regression claim.

## What the controller actually does

The adaptive policy verifies 10,627 proposed tokens versus 12,510 for fixed-8: about **15% fewer proposals**. It accepts 4,847 versus 5,040: about **4% fewer accepted proposals**. Fewer proposals therefore do not automatically produce lower elapsed time.

It takes **469 ordinary cooldown rounds**, including **413 in the ORIGINAL sections** of the phase workloads. It takes no cooldown rounds in the measured COPY sections. This confirms that the implementation responds to low-reuse regions, but the response is not enough to beat fixed-8 overall.

Elapsed time for lookup and controller bookkeeping totals approximately **0.154 seconds** across the sixty adaptive runs. Speculative exploration/probe rounds consume **11.45 seconds**, but this is their entire observed round cost, not a measured counterfactual amount of wasted work. Each round can still emit useful target tokens. These observations suggest investigating proposal length and verification economics before focusing on Python controller micro-optimizations; this is an engineering inference, not a causal ablation.

## Evidence and reproduction

| Evidence | Artifact |
|---|---|
| Development scores and immutable selection | [selection.lock.json](../benchmarks/v2/selection.lock.json) |
| All evaluation outputs, tokens, traces, and timings | [raw.jsonl](../results/v2/evaluation/raw.jsonl) |
| Protocol/source/split/order/host audit | [protocol-audit.json](../results/v2/evaluation/protocol-audit.json) |
| Full statistics, sensitivity, and per-prompt results | [summary.md](../results/v2/evaluation/summary.md) |
| Phase-specific acceptance and fallback accounting | [phase_summary.md](../results/v2/evaluation/phase_summary.md) |
| Reproduction commands and frozen methodology | [v2-protocol.md](v2-protocol.md) |

The conclusion is scoped: prompt lookup improves same-precision FP32 generation on this small public-data-derived workload mixture, with exact observed token parity. The adaptive controller has not earned a superiority claim over the simpler fixed configuration. This does not resolve native BF16 divergence, establish semantic answer quality, demonstrate sustained multi-user throughput, or generalize to all models and contexts. V1 and V2 aggregate rates must not be directly compared because their workloads, caps, and instrumentation differ.
