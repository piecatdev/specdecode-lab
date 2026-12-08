# Native-BF16 independent prompt check (frozen before execution)

This check tests the Metal MLP verifier already committed as `1a271d6` on twelve newly written prompts that were not used to select its kernel geometry or tune its performance. The prompts span exact copying, extraction, code edits, arithmetic, open writing, translation and summarization. Their mix is deliberately varied, not a random sample of all model uses.

The immutable prompt subset is `benchmarks/bf16-holdout-01.jsonl` (SHA-256 `f50b016718c09f99baf71ae5331575c579bd0801b643cd349effb71eeca2759e`). The earlier ten evaluation prompts are preserved as `benchmarks/prompts-before-holdout.jsonl`. The worker runs the combined `benchmarks/prompts.jsonl` (SHA-256 `c81ecbc8f703ee5811f4fad0162a19be88c741af59ad761188ec10d225651cd3`) because its already running process accepts the existing `evaluation` split. **Only the twelve `holdout_` IDs count in the primary analysis.** The exact IDs, source hashes and predetermined analysis are recorded in `benchmarks/bf16-holdout-01.lock.json`.

The predeclared run uses native BF16, two repeats, a 96-token cap, randomized paired mode order with seed `20261205`, and the same pinned model on the M3 Pro. It includes stock, plain, original fixed8, its serial shadow, the Metal wavefront candidate, and its serial shadow. Each prompt gets a fresh cache. There is no kernel change after the suite is locked and before reading its results.

The result passes the **observed parity gate** if all 24 full candidate outputs match the paired BF16 stock outputs and every audited newly committed K/V position matches the serial shadow. The **aggregate speed gate** is `sum(stock request seconds) / sum(candidate request seconds) > 1` over the twelve holdout prompts and two repeats. We also report each repeat and task category, including regressions. A failure at either gate is reported as such, with no case replacement or post-result tuning for this locked check. This finite check cannot establish universal numerical equivalence or future hardware performance.

## Result (frozen `bf16-holdout-01` run)

The recorded suite hash and all locked source hashes match the benchmark metadata. The artifact audit reports 264 complete rows and unchanged source hashes. Its eight output failures are all from the **original** `fixed8` mode (four prompt/repeat pairs); none are from the Metal candidate. The predeclared analysis of the twelve new prompts gives:

| Gate or timing | Result |
|---|---:|
| Candidate full-output parity versus stock | **24/24** |
| Candidate shadow committed K/V differences | **0/238** audited proposed blocks |
| Candidate shadow immediate decision differences | **0/238** |
| Stock summed request seconds, 24 runs | **53.435 s** |
| Candidate summed request seconds, 24 runs | **51.026 s** |
| Aggregate stock/candidate time ratio | **1.047×** |
| Repeat 0 / repeat 1 ratios | **1.056× / 1.039×** |
| Candidate width-8 verification median | **91.2 ms** (228 rounds) |

The **predeclared observed parity and aggregate speed gates pass**. The gain is modest and task dependent:

The historical gate above calls the recorded sequences “full outputs.” In the raw stop reasons, **10/24 candidate requests reach EOS** and **14/24 stop at the 96-token cap**, with the same stock token IDs through the observed prefix. Only the ten EOS cases compare completed generations; the other fourteen compare length-limited continuations. This distinction does not change the predeclared gate but narrows its interpretation.

| Holdout category | Stock/candidate time ratio |
|---|---:|
| Copy | 2.022× |
| Extraction | 1.143× |
| Code edit | 1.038× |
| Open | 0.940× |
| Reasoning | 0.779× |
| Summary | 0.934× |
| Translation | 0.947× |

As a descriptive uncertainty check, resampling the twelve prompt IDs with replacement 20,000 times (both repeats kept together, seed `20261205`) gives a percentile 95% interval of **[0.896, 1.270]** for the aggregate ratio. This post-run interval includes 1: the sample does **not** establish a broadly reliable speedup across a changing prompt mix. It does strengthen the empirical BF16 parity result on new cases, while showing how strongly acceptance and workload composition affect latency. The benchmark cap is 96 generated tokens, and the finite cache comparison covers newly committed K/V positions at audited rounds.

Reproduce the exact subset analysis from the local raw rows by filtering for IDs in `benchmarks/bf16-holdout-01.lock.json`; the worker benchmark also measured the earlier ten cases because its running process supported only the existing `evaluation` split. The ignored local output is `results/bf16-diagnostics/bf16-holdout-01/`. SHA-256: metadata `0aa4b52d5b7390736cc87eb2c1e30e6f909b11511440468c579dd916b4796129`; raw rows `0bca852bbd8ea5a11763104a3d2fd6c37702b8720e7a0f789a5f1fd6a4b33f55`; audit `2e2bde1559b98dc3c5add9b684f693b5f1f840baa1a8bd62ca6524e67fabe0c5`.
