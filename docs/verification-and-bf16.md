# Verifier economics and BF16 numerical parity

This historical roadmap follows the frozen V2 evaluation. The [tiled verifier](tiled-verifier.md) implements the later projection and attention changes and has its own independent test protocol. The earlier measurements remain tied to the historical engine. The V2 evaluation selection lock deliberately rejects the new engine hash. Reproduce historical V2 with its captured `results/v2/evaluation/source/` snapshot; make a fresh development selection and independent evaluation set for any new performance claim.

## Final objective

Build a **native-BF16, parallel block verifier on Apple Silicon** that yields the same greedy tokens and committed KV-cache state as the serial stock generator on a broad, independent evaluation suite, while reducing full-request wall time against **native BF16 stock**. The outcome must be measured on multiple workload categories and, ideally, a second model. Exact observed parity on finite tests is an empirical claim; universal bitwise equivalence requires a separately justified numerical invariant. FP32 speedups, matching final text alone, or a cache that is already different do not meet this goal.

The immediate engineering milestone is a *shadow verifier*: start block and serial verification from the same cache, keep the serial result as the reference, and record the first decision or cache-state disagreement. This mode is deliberately expensive. It supplies a serial-equivalent correctness control and a measured cost ceiling for fixing numerical divergence. Once the first divergent operation is localized, a targeted shape-stable parallel path can replace the expensive replay. A heuristic margin gate alone cannot certify cache equivalence.

### Implemented shadow control

`fixed8_shadow` is now an opt-in experimental mode in `specdecode/engine.py`. For every nonempty proposal, it clones the current serial cache, computes the ordinary block verification on the clone, and separately verifies the same candidate tokens **one at a time** on the authoritative cache. It commits only the serial tokens and retains only the serial cache. After aligning the committed lengths, it compares the newly committed K/V positions at every layer. The trace distinguishes first token-decision disagreement, cache disagreement, and the extra block/shadow time. A lookup miss takes one serial ordinary step without an unnecessary clone.

This gives a serial-equivalent *custom-loop* reference by construction, conditional on the same initial state and sampler path. Stock MLX-LM parity still requires measurement because its scheduling and kernels can differ. The shadow's extra block computation makes it a correctness and cost diagnostic, **not a speedup**. A block can match every emitted token and still have different K/V values; the latter is counted separately.

Run the diagnostic on the historical V1 prompts only as an exploratory test; they have already been observed and cannot serve as a new held-out evaluation:

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/benchmark.py \
  --split evaluation --dtype native --max-tokens 96 --repeats 3 \
  --modes stock plain fixed8 fixed8_shadow \
  --output results/bf16-diagnostics/shadow-01
.venv/bin/python scripts/report_shadow.py results/bf16-diagnostics/shadow-01
```

The next substantive optimization must make the block branch's **committed cache** numerically compatible with the serial branch without always running that serial branch. Its correctness gate is both token decisions and active K/V state, followed by full-output parity and end-to-end BF16 timing. A token-only margin check is insufficient.

The first local Metal run and the new [serial-shaped Qwen2 candidate](bf16-live-probe.md) are now documented separately. The candidate schedules one-token operations layer by layer and exposes `fixed8_stable` and `fixed8_stable_shadow` modes. This is an experimental implementation, not a parity or speedup claim; the linked report gives the precise next run and decision gate.

For the first divergent offset, the Qwen2-specific [layer tracer](../scripts/trace_bf16_layers.py) compares hidden activations and newly written K/V at every transformer layer. It first verifies that its instrumented block and serial forwards give exactly the same logits as normal model calls at those shapes; if instrumentation changes either result, it raises an error rather than attributing a layer. Run it at a measured mismatch offset, for example:

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/trace_bf16_layers.py \
  --id open_1 --offset 32 --width 8 \
  --output results/bf16-diagnostics/layers-open1-offset32.json
```

The offset above is an example, not a confirmed first mismatch under the changed engine. Select the actual offset from `diagnostic.json` or `shadow-summary.json` and the raw trace. The tracer supports only the unsharded pinned Qwen2 architecture; it does not generalize to other model families without an architecture-specific forward adapter.

For a **live speculative counterexample** from a new shadow run, the current engine records the actual pending and proposed tokens in each audited round. The tracer selects the earliest replayable cache or decision divergence, reconstructs the serial starting cache from the paired stock continuation, then compares per-layer activations and K/V for that exact proposal:

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/trace_bf16_layers.py \
  --run results/bf16-diagnostics/shadow-01 --kind either \
  --output results/bf16-diagnostics/first-live-layer-difference.json
```

`--kind decision` or `--kind cache` isolates one type. The replay requires the shadow and paired stock prefixes to agree before the round, the same pinned model and suite, and identical `specdecode` sources. It will refuse a stale run. Older shadow outputs lack the recorded proposals and cannot be replayed. A live proposal can include rejected tokens, so differences after the first rejection describe a counterfactual path; only the accepted prefix is a committed-cache comparison. The tracer still validates its own instrumented logits against the regular forwards before reporting a layer.

This improves *diagnostic precision*, not the target's decoding speed. Closing the final objective still requires a numerical block implementation that passes the token **and** committed-cache gates and a native-BF16 paired latency experiment on Metal. Neither result has been observed in this execution environment.

## 1. What the existing V2 traces say

[`verification-costs.md`](../results/analysis-v2/verification-costs.md) groups the 240 archived evaluation rows by **actual** verified proposal length. It reports observed median verification and round times, accepted/proposed counts, emitted tokens per round, and verifier time per emitted token. Rebuild it without a GPU:

```bash
.venv/bin/python scripts/analyze_verification.py
```

Among the adaptive rounds, actual widths 2, 4, and 8 have 206, 196, and 1,167 observations. Their median verifier times are approximately 55.5, 56.4, and 58.6 ms, while they emit 1.90, 2.35, and 4.72 tokens per round on average. These are **selected, differently distributed rounds**, not an experiment that isolates block width. There are only five adaptive width-1 rounds, all on one prompt; they are not an ordinary one-token baseline. Lookup misses, prefill, cache effects, controller updates after the round timer, and complete request timing matter too.

### Controlled width measurement

[`profile_verification.py`](../scripts/profile_verification.py) measures widths **0, 1, 2, 4, 8** from cloned copies of the *same* cache at several fixed positions. Width 0 is an ordinary one-token target step; width *k* means the target sees *k + 1* input positions, including the pending committed token. Each block uses a teacher-forced continuation from stock output and randomized width order. Cache construction and cloning are outside timing; prediction materialization and synchronization of both streams are inside timing. It records source, model, environment and host snapshots.

On an Apple Silicon Mac with Metal, with no other GPU benchmark running:

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/profile_verification.py \
  --dtype float32 --output results/verification-profiles/fp32-01
.venv/bin/python scripts/summarize_profile.py results/verification-profiles/fp32-01
```

Use a fresh output directory for each run. The same profiler supports `--dtype bfloat16`. Its paired cost ratios measure **shape cost only**. Teacher-forced proposals are not sampled from lookup and do not estimate acceptance. Compare their cost curve with the observed acceptance counts; do not multiply aggregate medians from different prompt mixes into a purported speedup. Any candidate policy still needs full paired end-to-end testing against stock and fixed-8.

## 2. BF16 diagnosis in two separable stages

The pinned stock `mlx_lm.generate.generate_step` computes `logits - logsumexp(logits)` and then applies greedy `argmax`. Previously, the custom engine took `argmax` directly on logits. The new `stock_greedy` helper applies the stock transformation at the first custom token and each verification position. This removes one known implementation difference, but no new BF16 parity result has been measured yet. The changed FP32 engine also requires a fresh run before its earlier performance numbers can be attributed to it.

[`diagnose_bf16.py`](../scripts/diagnose_bf16.py) makes two distinct checks from historical divergence-prone prompt IDs:

1. Generate full BF16 sequences with stock, custom ordinary decoding, and fixed-8; record the first differing token position.
2. From an identical, serially constructed cache and a stock teacher-forced continuation, compare block and serial logits at widths 1, 2, 4, 8. Record changes from normalization *within* each shape and differences *between* shapes after normalization.

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/diagnose_bf16.py \
  --output results/bf16-diagnostics/normalized-01
```

This separates a sampler-path difference from block-forward numerical differences. It does **not** prove that the two caches remain identical after a speculative rollback or that all future tokens match. The existing [teacher-forced numerical probe](../results/numerics.json) found BF16 block/serial argmax differences at widths 4 and 8 using direct logits; the new diagnostic asks whether these persist under stock's normalization. The historical [BF16 benchmark](../results/bf16/summary.md) remains unchanged.

## Decision gates

| Observation | Next implementation step |
|---|---|
| Custom ordinary BF16 diverges from stock | Inspect prefill boundaries, stock sampler and cache state before interpreting speculation |
| Ordinary matches; block and serial normalized argmax differ | Study shape-dependent kernels/precision and measure the cost of any serial replay or other numerical remedy |
| Teacher-forced decisions match; full fixed-8 still diverges | Trace first mismatch, cache rollback and pending-token invariant at that exact position |
| BF16 output parity passes on an expanded, held-out suite | Run paired same-precision latency comparisons against native BF16 stock and fixed lengths |

None of these gates implies universal bitwise equivalence. A small logit margin or a fallback after the fact cannot repair a cache that has already diverged.
