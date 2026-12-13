# Tiled verifier results

The [frozen protocol](../../benchmarks/tiled-02.lock.json) compares 24 previously unmeasured, author-written prompts on the M3 Pro. Each category contains three prompts. The primary metric divides the sum of stock full-request times by the sum of candidate times. All measured trials are retained. The [implementation and reproduction guide](../../docs/tiled-verifier.md) explains the reference, prefill, sampler, audit and warmup. These experiments use different prompts and lengths from V2 and the first BF16 holdout.

## Native BF16

[Per-request timings, bootstrap intervals and hashes](bf16.json) cover 24 prompts × 3 repeats × 5 modes, with a 192-token limit. The benchmark generated 8,889 output tokens per mode.

| Mode | Seconds | Tokens/s | Stock time / mode time [95% interval] | Matching sequences |
|---|---:|---:|---:|---:|
| Stock MLX-LM | 243.686 | 36.48 | 1.000× | Reference |
| Earlier Metal wavefront | 237.764 | 37.39 | 1.025× [0.925, 1.157] | 72/72 |
| Tiled fixed-8 | 164.101 | 54.17 | 1.485× [1.281, 1.792] | 72/72 |
| **Tiled reuse** | **144.696** | **61.43** | **1.684× [1.427, 2.094]** | **72/72** |

**Tiled reuse cut total time by 40.6% versus stock.** The three repeat ratios were 1.687×, 1.664× and 1.702×. All 72 paired times favored the candidate over stock. Fifty-one generations reached EOS and 21 stopped at the limit. The separate serial shadow matched stock on all 72 runs and found zero token-decision or byte-level K/V differences across 4,665 proposed blocks covering 8,769 newly committed positions. Its 398.472 seconds are excluded from direct timing comparisons.

Two comparisons separate the effects of the changes.

* Holding lookup fixed, both fixed-8 verifiers accepted 3,381 of 9,093 proposals over 5,436 rounds. The tiled kernel reduced the median width-eight verification time from 92.83 to 29.42 ms. The candidate with the new policy was 1.643× [1.485, 1.855] as fast as the earlier wavefront implementation.
* With tiled projections in both methods, the new policy reached 1.134× [1.103, 1.180] versus fixed-8. It made 4,713 rounds, accepting 4,104 of 17,502 proposals. The acceptance fraction fell, but the number of target invocations also fell. Six of 72 individual comparisons favored tiled fixed-8. Summing repeats per prompt, tiled fixed-8 won on the timetable extraction (`t2_train`, reuse/fixed speed ratio 0.902×).

| Workload | Earlier wavefront | Tiled fixed-8 | Tiled reuse |
|---|---:|---:|---:|
| Copy | 1.765× | 4.351× | 7.990× |
| Extraction | 1.078× | 1.766× | 1.861× |
| Code edit | 0.955× | 1.568× | 1.789× |
| Reasoning | 0.827× | 1.262× | 1.420× |
| Open writing | 0.870× | 1.021× | 1.102× |
| Translation | 0.934× | 0.973× | 1.116× |
| Summary | 1.175× | 1.838× | 1.955× |
| Mixed | 1.213× | 1.748× | 2.089× |

As a post-hoc check, excluding the three copy prompts leaves **1.499× [1.336, 1.730]** versus stock. Restricting the sample to reasoning, open writing and translation leaves **1.227× [1.114, 1.358]**. The aggregate depends on the workload. Median time to first token was 105.0 ms for reuse and 117.2 ms for stock, with similar observed allocator peaks of 3.27 GiB. All 720 host snapshots were on AC with nominal thermal state.

## FP32

[Per-request timings, bootstrap intervals and hashes](fp32.json) cover 24 prompts × 2 repeats × 5 modes with the same 192-token limit. There were 5,802 observed tokens per mode. Ten of the 24 prompts gave different stock sequences in FP32 and BF16. Each comparison uses its own same-precision stock reference.

| Mode | Seconds | Tokens/s | Stock time / mode time [95% interval] | Matching sequences |
|---|---:|---:|---:|---:|
| Stock MLX-LM | 302.674 | 19.17 | 1.000× | Reference |
| Ordinary fixed-8 | 197.189 | 29.42 | 1.535× [1.315, 1.867] | 48/48 |
| Tiled fixed-8 | 194.411 | 29.84 | 1.557× [1.328, 1.901] | 48/48 |
| **Tiled reuse** | **173.253** | **33.49** | **1.747× [1.484, 2.163]** | **48/48** |

Tiled reuse cut total time by **42.8%** versus stock, with 1.719× and 1.776× in the two repeats. All 48 paired times favored the candidate over stock. Thirty-six generations reached EOS and twelve stopped at the limit. The serial shadow matched stock on all 48 runs with zero decision or K/V differences across 3,038 proposed blocks and 5,720 newly committed positions. Its 483.267 seconds are diagnostic overhead. All 480 host snapshots were on AC with nominal thermal state.

The new strategy was 1.138× [1.096, 1.186] as fast as ordinary fixed-8, and 1.122× [1.082, 1.167] as fast as tiled fixed-8. Both fixed controls made 3,536 rounds and accepted 2,218 of 5,926 proposals. Tiled reuse made 3,072 rounds and accepted 2,682 of 11,184. Both fixed controls won on `t2_train` and `t2_order` when summing repeats per prompt. For those prompts the reuse/ordinary fixed speed ratios were 0.844× and 0.995×. This is a new proposal policy and evaluation. The historical V2 controller result remains unchanged.

| Workload | Ordinary fixed-8 | Tiled fixed-8 | Tiled reuse |
|---|---:|---:|---:|
| Copy | 4.572× | 5.066× | 6.974× |
| Extraction | 1.856× | 1.917× | 1.961× |
| Code edit | 1.610× | 1.620× | 1.879× |
| Reasoning | 1.241× | 1.296× | 1.382× |
| Open writing | 1.040× | 1.035× | 1.186× |
| Translation | 1.002× | 0.976× | 1.157× |
| Summary | 1.852× | 1.921× | 2.107× |
| Mixed | 1.912× | 1.863× | 2.096× |

Excluding the copy prompts in a post-hoc check gives **1.560× [1.388, 1.807]** against FP32 stock. The ratio for reasoning, open writing and translation alone was **1.265× [1.176, 1.387]**. Median time to first token was 148.9 ms for reuse and 173.1 ms for stock. Both allocator peaks were about 6.51 GiB.

## Interpretation

The intervals resample paired prompt IDs, retaining all repeats of each sampled ID. They measure sensitivity to this small prompt mix on one device. The intervals for comparisons against the fixed controls are descriptive. Cache parity refers to the candidate's audited positions. The fixed controls have token comparisons only. No semantic quality, energy, concurrent request or other hardware claim follows from these data.

The [compact reports](.) include every request time, reference token counts and hashes, audit totals, and identifiers for the local raw logs and metadata. The benchmark stores full token IDs, host observations, round traces and source snapshots under the ignored `results/bf16-diagnostics/` directory. Main run names are `tiled-02-bf16` and `tiled-02-fp32`. The two precision targets and exploratory runs are never pooled.

## Supplemental checks

### Longer continuations

For each precision, every prompt that hit the original 192-token limit was rerun once from scratch with a 768-token limit. The direct and shadow modes matched every paired stock sequence and all original prefixes. These selected cases are separate from the primary results.

| Precision | Matched | EOS | Capped at 768 | K/V or decision differences | Stock / reuse | EOS cases only |
|---|---:|---:|---:|---:|---:|---:|
| [BF16](bf16-caps.json) | 7/7 | 6 | 1 | 0/1,225 | 1.936× | 1.581× |
| [FP32](fp32-caps.json) | 6/6 | 4 | 2 | 0/1,102 | 2.354× | 1.845× |

The stock answer for `t2_walk` ends with a repeating 13-token cycle in both precisions. The FP32 answer for `t2_order` also repeats text and hits the extended cap. Such repetition makes prediction easier and can inflate the apparent speed gain. Matching these tokens preserves the model's mistakes.

To regenerate the subset, filter the original JSONL in file order for the IDs in the matching `*-caps.json` report's `prompts` object. Use the same paired runner with that suite, `--balanced --max-tokens 768 --repeats 1 --modes stock reuse_tiled reuse_tiled_shadow`, the corresponding dtype and a new output directory. Run the artifact check and tiled report without the primary lock.

### Replaying the earlier BF16 failures

A separate [96-token replay](legacy.json) ran one repeat of the five native BF16 modes on the evaluation split of [the earlier suite](../../benchmarks/prompts.jsonl). This is a regression test on inspected prompts. Stock reproduced all 22 archived reference sequences. The new verifier matched all 22, including every prompt with a previous failure in the [original experiment](../bf16/audit.json) or the [first holdout run](../figure-data/bf16-holdout.json). The serial check found zero decision or K/V differences in 894 proposed blocks, including 307 on the five previously failing prompts.

| Earlier failure | Earlier mode with a token mismatch | Matched tokens | Stock / reuse |
|---|---|---:|---:|
| `open_0` | Fixed 2, 4 and 8 | 96 | 1.251× |
| `open_1` | Fixed 2, 4 and 8 | 96 | 1.049× |
| `reason_1` | Cost controller | 96 | 1.143× |
| `holdout_edit_python` | Fixed 8 | 96 | 1.658× |
| `holdout_extract_table` | Fixed 8 | 78 | 3.190× |

The aggregate replay ratio was 1.895× versus stock and 1.676× versus the earlier Metal wavefront. Five of 22 generations finished at EOS and 17 matched through the cap. The tiled fixed-8 control beat tiled reuse on `copy_0` and `holdout_extract_table`. The new path is opt-in. The original methods remain available as controls and can still diverge in native BF16.
