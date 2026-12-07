# Next experiment: verifier economics and BF16 numerical parity

This work follows the frozen V2 evaluation. It changes `specdecode/engine.py` and therefore **does not retroactively change any V1/V2 result**. The V2 evaluation selection lock deliberately rejects the new engine hash. Reproduce historical V2 with its captured `results/v2/evaluation/source/` snapshot; make a fresh development selection and independent evaluation set for any new performance claim.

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
