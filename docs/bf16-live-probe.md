# Native-BF16 live counterexample and shape-stable candidate

## Observed run (M3 Pro, 7 December 2026)

A local Metal run of the pinned Qwen2.5-1.5B model used the ten evaluation prompts, 96-token cap, one repeat, randomized mode order and native BF16. It is an exploratory diagnostic, **not** an independent held-out performance result. Its source snapshots and complete raw trace are in the local `results/bf16-diagnostics/shadow-live-01/` directory, which is intentionally excluded from Git. SHA-256: metadata `9820a30f0d7eacb2c67da4cce176a91888215465b89e79759adafe53452dbb86`, raw rows `a26177debb09f844ea55329125e4635a3032f59daaa579a4e5175dbc4ebc6106`, first-layer replay `c884e5fc1e88ac2f493032820ad0c8c0e02d6725bf927240209df6cf405699e3`.

| Mode | Same output as BF16 stock | Sum of single-run request times |
|---|---:|---:|
| stock | 10/10 | 25.807 s |
| plain | 10/10 | 27.120 s |
| fixed8 | 8/10 | 13.954 s |
| fixed8_shadow | 10/10 | 31.581 s |

`fixed8` first diverges at token 21 (`open_0`) and 34 (`open_1`). The shadow audits 125 nonempty proposals: zero immediate token-decision disagreements, **125 committed K/V disagreements**, maximum absolute K/V difference 0.25. Its cache is serial by construction and is slower. Matching the first decision of a block therefore does not certify its future output.

The earliest replayable cache mismatch is `edit_0` at output offset 1, using six actual draft tokens. Instrumented and ordinary logits agree exactly at both shapes. Block and serial predictions agree for the forced seven positions, but the hidden state differs at layer 0 (maximum absolute difference 0.015625); K/V first differs at layer 1 (0.0625). At the final layer the hidden difference reaches 4.0. The comparison includes rejected draft positions, so only the accepted prefix corresponds to committed cache.

## Implemented candidate: layer-wise, serial-shaped scheduling

`fixed8_stable` replaces the multi-token target forward with `qwen2_stable_forward`: it advances all candidate positions **one transformer layer at a time**. Within each layer, each position uses the ordinary one-token Qwen2 operations and growing per-layer KV cache; the next layer starts after all its inputs have been queued. This preserves the serial operator shapes, including attention and final vocabulary projection, while changing the dependency schedule. A decoder layer's token inputs come entirely from the previous layer; its K/V are computed from those inputs, not from its own outputs at earlier positions. This makes the layer-wise schedule causally valid for this pinned architecture. Lazy evaluation, cache mutation and GPU kernel selection still require an exact comparison on Metal.

`fixed8_stable_shadow` runs that candidate on a cloned cache alongside authoritative serial verification. It records both immediate token and committed-cache disagreements independently. The candidate is restricted to unsharded Qwen2 and ordinary KV caches. **Neither its parity nor its speed has been measured yet.** The old run predates this change and must not be used to claim that it works.

On the same Mac, run a new paired exploratory check:

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/benchmark.py \
  --split evaluation --dtype native --max-tokens 96 --repeats 1 \
  --modes stock plain fixed8 fixed8_shadow fixed8_stable fixed8_stable_shadow \
  --output results/bf16-diagnostics/stable-01
.venv/bin/python scripts/report_shadow.py results/bf16-diagnostics/stable-01
```

The benchmark returns status 2 if a mode fails token parity, after writing all rows. For the stable candidate, require **zero cache differences across audited rounds**, full stock token parity, and then a separate repeated paired BF16 timing run before claiming any acceleration. If stable still differs at a layer, inspect its first mismatch before optimizing kernels further. One repeat on ten previously inspected prompts cannot establish broad generalization or stable speed.

## First shape-stable result

The paired exploratory run `results/bf16-diagnostics/stable-01/` on the same M3 Pro passed **10/10** full-output stock comparisons for `fixed8_stable`, with **0/125** cache differences and **0/125** immediate decision differences in its serial shadow. The original `fixed8` again passed only 8/10, and its cache differed on all 125 audited blocks. These observations support the numerical scheduling hypothesis on this sample, but do not prove universal equivalence.

The stable candidate was slower: sum of ten request times **37.173 s**, versus BF16 stock **26.155 s** and custom serial **27.374 s**. It delivers about **0.70×** stock throughput on this run. Shadow spent 54.727 s. The optimization objective is therefore still open. Metadata SHA-256 `e2aa32b0cbca2e267801807fb94e11b75823a8dee1fb4a8b4a7c1cb0374e553e`; raw rows `578e916cf020f389c08e7d1d0bc186dacdd064e81a497038a6ef98126fc0a3cb`.

### Next candidate: batch Q/K/V projections only

`fixed8_projected` batches the three attention Q/K/V projections across candidate positions within each Qwen2 layer. RMS normalization, per-position rotary embedding, one-token attention, output projection, MLP and final head retain the serial shapes. `fixed8_projected_shadow` compares the resulting decisions and committed cache with serial execution. Batched BF16 projection may change rounding; it is **not** known to be equivalent until the new run establishes both gates. This narrower substitution tests whether the cost of many one-token matrix-vector products can be reduced without reintroducing KV drift.

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/benchmark.py \
  --split evaluation --dtype native --max-tokens 96 --repeats 1 \
  --modes stock plain fixed8 fixed8_shadow fixed8_stable fixed8_stable_shadow \
          fixed8_projected fixed8_projected_shadow \
  --output results/bf16-diagnostics/projected-01
.venv/bin/python scripts/report_shadow.py results/bf16-diagnostics/projected-01
```

## Batched Q/K/V result and cache-write experiment

The paired `projected-01` run on the same M3 Pro rejected this candidate: `fixed8_projected` matched stock in only **8/10** complete outputs, and its shadow found **118/125** cache differences despite zero immediate decision differences. Its ten requests took **32.240 s**, against **24.308 s** stock. Median width-8 verification was 186 ms (stable: 202 ms; ordinary BF16 block: 27 ms). Saving roughly 16 ms per block is insufficient and lost numerical equivalence. Metadata SHA-256 `a00d295015a5a02f20e5d8388c467307f9cf74f47e6357d1fc6947ea26c0532c`; raw rows `df2189c2b93e667d7b564293aef4de9be87d3274b71b80c316e817c5b569cfd6`.

The next candidate, `fixed8_wavefront`, keeps Q/K/V projections at one-token shape but queues all of a layer's projections before a **single** contiguous KV append. Each token's one-query attention reads only its causally valid prefix of that layer's cache; output projections, MLP and final head retain one-token shape. `fixed8_wavefront_shadow` compares its committed cache and decisions with serial. The construction follows the Qwen2 dependency graph, but lazy cache mutation and GPU kernel behavior still need empirical validation. It is not yet a performance claim.

```bash
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/benchmark.py \
  --split evaluation --dtype native --max-tokens 96 --repeats 1 \
  --modes stock plain fixed8 fixed8_shadow fixed8_wavefront fixed8_wavefront_shadow \
  --output results/bf16-diagnostics/wavefront-01
.venv/bin/python scripts/report_shadow.py results/bf16-diagnostics/wavefront-01
```

## Wavefront result and current verdict

The paired `wavefront-01` run on the same M3 Pro passed **10/10** full-output stock comparisons for `fixed8_wavefront`, with **0/125** cache differences and **0/125** immediate decision differences in its shadow. The original block verifier again differed in all 125 audited caches and passed only 8/10 outputs. The wavefront candidate took **32.945 s** across ten requests, against BF16 stock **25.009 s**. Its median width-8 verification cost was **186.6 ms**. Metadata SHA-256 `d82db49ee8405a2cfd0b076f90abd6ccb9c49dea918d1fb7fbf18095692ae899`; raw rows `b99f79d4eafa268bef024c0489ba0115faff9e767cd69e8a3a35a9c0ae83f366`.

The [campaign table](bf16-campaign.md) compares all four local exploratory runs and computes a rough width-8 break-even cost. In this last run, those rounds emitted 5.12 tokens on average and a plain target step took about 25 ms, implying roughly **128 ms** per width-8 round for parity with serial work. Wavefront needs about **31.5%** less time just to reach that crude round-level threshold; request-level performance must still be measured. A small scheduling or cache-write change is not enough on this hardware. A material acceleration with exact BF16 cache would need substantially more work on GPU kernels or a different numerical strategy, followed by new independent evaluation. We do not present one of these slower correct modes as a speedup.

The next worker-controlled probe compiles the one-token residual normalization/MLP section of the wavefront layer. It keeps attention and Q/K/V shapes unchanged. The shadow checks whether compilation changes any committed K/V value; paired request timing then determines whether kernel fusion is material. Its run is identified by its captured source hashes, since the experimental `fixed8_wavefront` implementation is changing.

That `wavefront-compiled-01` probe retained 10/10 full-output parity and 0/125 shadow K/V differences, but did not reduce the relative cost. Its width-8 median was 220.6 ms, against about 186.6 ms in the earlier uncompiled run; stock also slowed from 25.009 to 30.182 s across requests, so the across-run absolute difference includes machine-state variation. Within this run wavefront took 40.067 s against stock 30.182 s. The compiled step has been removed. The next worker probe combines the one-token Q/K/V matrices into a single cached projection. It reduces per-token projection dispatches while preserving input shape, but changing the output matrix width may alter BF16 arithmetic; the cache shadow is the gate.

`qkv-fused-cal-01` kept 0/15 cache differences and 2/2 full-output parity for the candidate on the short calibration prompts. It was still slower than BF16 stock (4.762 s versus 4.219 s summed). The next candidate retains this combined Q/K/V projection and additionally combines the two large MLP gate/up projections per token. This may change BF16 rounding and is evaluated with the same cache gate before any full-run timing interpretation.

`mlp-fused-cal-01` also kept 0/15 cache differences and 2/2 full-output parity, but remained slower than stock (4.540 s versus 3.559 s). The new `fixed8_wavefront` trial uses the proposal index as a **batch dimension**, with a one-row matrix per proposal. It batches Q/K/V and MLP projections across those rows while each attention call still reads its causal prefix. The prior `fixed8_projected` experiment used the proposal index as the matrix row dimension instead; that changed BF16 cache values. A batch dimension may still trigger a different kernel, so exact K/V comparison is mandatory before considering timing.

`batched-gemv-cal-01` reduced median width-8 verification to **58.5 ms** and total calibration time to 2.600 s against stock 3.369 s. It failed correctness: 15/15 audited caches differed and the direct mode passed only 1/2 outputs. The next isolation trial keeps only the **MLP gate/up/down projections** batched and returns Q/K/V to one-token calls. This tests whether the fast path can retain serial K/V and decisions.

`mlp-batch-cal-01` also differed in 15/15 caches, so MLP batching alone is enough to change downstream K/V. The following trial batches only gate/up and evaluates the down projection with each single-token tensor. This isolates which MLP projection first changes the hidden state; it is still an exploratory candidate, not an accepted verifier.

`gate-up-batch-cal-01` again differed in 15/15 caches. The next controlled trial restores serial gate/up and batches only the MLP down projection, retaining serial Q/K/V and attention. It isolates the remaining large projection before pursuing custom kernels that reproduce serial BF16 reduction order.

`down-batch-cal-01` also differed in 15/15 caches. The new experimental Metal GEMV in `specdecode/metal_gemv.py` calculates each token's down projection in a single multi-token launch while retaining a serial-shaped reduction inside each token. Its initial geometry mirrors one pinned MLX GEMV variant; the exact stock dispatch parameters have not yet been confirmed, so bitwise cache equality is the first gate. The custom kernel is not used by the stock or existing historical experiments.

## Native Metal GEMV: exact cache and a first speedup

The first custom down-projection geometries (`metal-down-cal-01` and `metal-fma-cal-01`) did not pass the cache gate: 14/15 audited blocks differed. An eight-SIMD-group geometry (`metal-bm8-cal-01`) passed 0/15 cache differences and 2/2 full-output comparisons. In `metal-bm8-eval-01`, it retained 10/10 full-output parity and 0/125 cache differences, but took 37.970 s versus 31.905 s stock; its width-8 median was 228.2 ms. Exact arithmetic alone was not enough.

The next implementation uses the same independent-token Metal GEMV for all three large MLP projections (gate, up, down), once per layer and proposal block. The `metal-mlp-cal-01` run passed 2/2 outputs and 0/15 committed-cache comparisons. The full `metal-mlp-eval-01` run passed **10/10** complete-output comparisons and **0/125** audited committed-cache differences. Summed request times were **21.948 s versus 26.657 s** for native-BF16 stock, a paired aggregate time ratio of **1.214×** in favor of the candidate. Median width-8 verification cost was **92.6 ms** across 113 blocks, compared with 228.2 ms for the down-only prototype in a separate run. The ordinary width-8 block verifier was faster but failed output parity (8/10) and differed on all 125 audited caches.

The shadow executes serial verification as an authoritative control and measures candidate cache on a separate branch; its 41.110 s is diagnostic overhead, not candidate latency. The cache audit covers newly committed K/V positions at sampled rounds, rather than a proof for every possible input. These ten prompts have been repeatedly inspected during development; this first timing run has one repeat, followed by the paired campaign below. The worker stores source hashes and raw traces under ignored `results/bf16-diagnostics/metal-mlp-eval-01/`.

A second paired campaign, `metal-mlp-repeat-02`, ran **two more repeats** at the same 96-token cap. Both repeats passed **10/10** complete-output comparisons; the shadow measured **0/250** committed K/V differences and zero immediate decision disagreements across both repeats. For repeat 0, stock took 25.972 s and the candidate 21.573 s (**1.204×**); for repeat 1, stock took 27.298 s and the candidate 22.226 s (**1.228×**). Median width-8 verification across 226 candidate rounds was **93.1 ms**. The baseline BF16 block mode still failed 4/20 output comparisons and differed on 250/250 audited caches. All 120 benchmark rows passed the artifact and source-hash audit; the four reported parity failures belong only to that original block mode.

This is a repeated native-BF16 speedup **with observed token and committed-cache parity on this suite**, not a universal equivalence claim. The benefit varies by task: `copy` and `extract` pairs ran about 1.45–1.97× faster; `edit` about 1.32–1.49×; `open` and most `reason` pairs ran slower. The summed request-time ratio is therefore workload dependent. These prompts were used during kernel development, so independent cases, longer generations and broader hardware coverage remain useful validation. The raw traces and exact source snapshots are in the ignored `results/bf16-diagnostics/metal-mlp-repeat-02/` directory.

| Local run | SHA-256 metadata | SHA-256 raw rows | SHA-256 audit |
|---|---|---|---|
| `metal-mlp-eval-01` | `d7c86d4ec340dc753c50cc6acd4d52c50b59657afc4cbb3d22da01c879f543a0` | `a790ca4a463d0ecbce370a702d83e9009dcb9a5f25af0e0077096f27598f0035` | `39f5e97a9d57b3b833658d8880dc67b8bb79b9430f83ba555420f4ff4b9583e9` |
| `metal-mlp-repeat-02` | `2c22f913cb017176d3ad40ce82739a8f631fbf9718a994ae928b1ff737236eb0` | `02c1e12306c7f9c963f149c7cb93d8fd2c975b2888f67284ae024bf5186171d4` | `b214f3c30838f4f76c8a5ae924764ddad34de7d73c52023df1fd3504469a270c` |

An independently written twelve-prompt extension subsequently retained **24/24** stock-matching observed token sequences and **0/238** audited cache differences, but its aggregate advantage narrowed to **1.047×**, with a prompt-resampled interval spanning 1. Ten requests reached EOS and fourteen were length capped at 96 tokens, so parity on the latter covers only that prefix. See the [frozen protocol and category results](bf16-holdout-protocol.md). The earlier ten-case aggregate should not be extrapolated to a general workload.
