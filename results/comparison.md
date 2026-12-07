# Final precision and policy comparison

All times use explicit synchronization of both default and generation streams. Ten authored evaluation prompts, three repeats, 96-token cap. Token counts include EOS if emitted.
Aggregate rates divide sums of per-prompt median output lengths by sums of median wall times. No model loading or tokenization is timed. Failed parity invalidates a behavior-preserving speedup claim.

| Mode | BF16 tokens/s | BF16 parity | FP32 tokens/s | FP32 parity |
|---|---:|---:|---:|---:|
| stock | 32.67 | 30/30 | 17.53 | 30/30 |
| plain | 32.03 | 30/30 | 17.54 | 30/30 |
| fixed2 | 48.74 | 24/30 | 26.45 | 30/30 |
| fixed4 | 55.40 | 24/30 | 31.03 | 30/30 |
| fixed8 | 59.78 | 24/30 | 31.85 | 30/30 |
| adaptive | 55.48 | 27/30 | 32.37 | 30/30 |

## Workload-specific speed ratios

| Precision | Category | Adaptive / stock | Fixed-8 / stock | Adaptive parity | Fixed-8 parity |
|---|---|---:|---:|---:|---:|
| BF16 | code_edit | 2.631x | 3.070x | 6/6 | 6/6 |
| BF16 | copy | 3.126x | 3.524x | 6/6 | 6/6 |
| BF16 | extraction | 3.688x | 4.443x | 6/6 | 6/6 |
| BF16 | open | 1.111x | 1.133x | 6/6 | 0/6 |
| BF16 | reasoning | 0.969x | 1.031x | 3/6 | 6/6 |
| FP32 | code_edit | 3.249x | 3.114x | 6/6 | 6/6 |
| FP32 | copy | 4.161x | 4.483x | 6/6 | 6/6 |
| FP32 | extraction | 4.066x | 4.673x | 6/6 | 6/6 |
| FP32 | open | 0.943x | 0.887x | 6/6 | 6/6 |
| FP32 | reasoning | 1.084x | 1.067x | 6/6 | 6/6 |

## Does the adaptive policy beat fixed-8?

Ratios below 1 mean adaptive is slower. These are exploratory timing comparisons when either method fails parity. Intervals use a paired hierarchical bootstrap: resample prompts, then paired repeat indices within each selected prompt (2,000 draws). Background load and thermals remain uncontrolled.

- BF16: adaptive throughput relative to fixed-8 = **0.928x**, paired hierarchical 95% interval [0.871, 1.010].
- FP32: adaptive throughput relative to fixed-8 = **1.016x**, paired hierarchical 95% interval [0.911, 1.094].

## Cross-precision caveat

- FP32 `stock` differs from BF16 stock in 9/30 paired output sequences.
- FP32 `adaptive` differs from BF16 stock in 9/30 paired output sequences.
- FP32 `fixed8` differs from BF16 stock in 9/30 paired output sequences.

FP32 exactly widens the original weight values but changes arithmetic and generally changes outputs relative to BF16. Precision runs are sequential, not interleaved, so cross-precision absolute timings are descriptive and may also reflect machine-state drift. Its speed ratios establish only a same-precision comparison; do not present them as exact preservation of native BF16 behavior.

See [BF16 details](bf16/summary.md), [FP32 details](fp32/summary.md), and the independent audit in each directory. Full numeric traces and source snapshots are retained. The [superseded experiments](exploratory/README.md) are excluded.
