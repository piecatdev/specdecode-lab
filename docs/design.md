# Design and reasoning

## Scope and choice

This is a single-request latency experiment on an Apple M3 Pro with 36 GiB unified memory. The target is the original Apache-2.0 Qwen2.5-1.5B-Instruct checkpoint, pinned by commit and SHA-256. It is intentionally small enough for quick local iteration. This does not establish scaling to 7B/70B models or multi-user serving.

The original prompt lookup proposer uses only previously observed token sequences. Copying, extraction, and editing offer reusable sequences without a second model's memory traffic, prefill, tokenizer compatibility checks, or cache synchronization. Open-ended writing and reasoning are included as counterexamples. This is a scoped engineering choice, not evidence that lookup beats neural drafting generally.

The current [tiled verifier](tiled-verifier.md) adds a separate proposal strategy that can reuse uncommitted predictions. Its extra hypotheses remain subject to target verification. The cost controller described below is preserved as an experimental control.

## What is original here

The project-owned work is a complete MLX verifier and cache rollback implementation, an online wall-time controller with explicit ordinary-decoding periods, an ablation harness, and a reproducible investigation of finite-precision token divergence. Prompt lookup, speculative verification, and adaptive draft lengths are prior art. No algorithmic novelty or state-of-the-art performance is claimed.

The controller evaluates draft lengths 2, 4, and 8. Four ordinary decoding rounds establish an initial per-token cost. Previously unmeasured lengths are explored. For length k, it estimates:

```text
expected committed tokens = 1 + sum(survival_probability[j] for j in 1..k)
estimated throughput = expected committed tokens / observed_round_seconds[k]
```

Survival means the probability that the *entire prefix* through a position is accepted, not independent token accuracy. Both survival and measured costs use an exponential moving average with weight 0.25 on new observations. Speculation must beat the ordinary-step estimate by 5%. If no length qualifies, the controller makes a two-token probe followed by eight ordinary rounds. This permits recovery after a workload change without probing every round. A request resets all controller state.

The round timer includes lookup, the synchronized verifier result, rollback, output handling, and index updates. Full request timing also includes policy updates and trace bookkeeping. Actual proposal length can be shorter than the requested arm, particularly near the generation limit. Costs are recorded under the actual length. This can delay exploration of longer arms on short matches; it is a limitation of the initial policy.

This policy cannot guarantee no slowdown: exploration costs time, observations are noisy, and ordinary decoding in our loop is not necessarily as fast as the stock asynchronous pipeline. The fixed-length modes and plain custom loop are necessary ablations. The initial benchmark must determine whether the controller earns its complexity.

## Cache invariant and correctness

After prefill, the first generated token is returned but has not entered the KV cache. At each subsequent round:

1. The cache represents the prompt and all committed output except the last token.
2. The active policy proposes at most k tokens using the current request.
3. The target receives `[last_committed_token] + proposals` in one causal forward pass.
4. Logits at position i predict proposal i. Only the contiguous matching prefix is accepted.
5. The first mismatching target prediction is committed, or a bonus prediction if all proposals match.
6. The verifier has cached all proposals. Trim exactly `drafted - accepted` positions. The correction or bonus token remains uncached for the next round.

The generation budget reserves one position for the correction/bonus token. The current engine stops a draft before any proposed EOS. The target can then emit EOS as its final prediction, included in the token IDs and counts. The engine discards the request cache at termination. The engine rejects caches that cannot be trimmed.

In exact arithmetic, greedy verification preserves the target's greedy sequence by induction on the accepted prefix. **This is not a proof of bitwise equivalence on actual BF16 GPU kernels.** Different forward-pass shapes can change rounding, logits, argmax, and later cache contents. A later one-token fallback does not undo numerical differences already introduced into the cache.

FP32 exactly represents the original BF16 weight values. Widening at load time changes computation precision and memory use, but does not train, quantize, or change weight values. FP32 remains finite precision: empirical token parity is still required, and is not a universal guarantee. FP32 outputs are not promised to match BF16 outputs.

## Architecture

```text
immutable checkpoint + prompt JSONL
               |
       randomized paired runner
               |
    +----------+----------------------------+
    |          |                            |
 stock MLX   custom plain             lookup proposer
 generate     loop                          |
    |          |                    fixed or cost policy
    |          |                            |
    |          +-------------------- target verifier
    |                                       |
    |                                accept + cache trim
    +-------------------+-------------------+
                        |
             full token IDs + raw timings
                        |
          parity gate + per-prompt summaries
```

The baseline is the installed, pinned `mlx_lm.generate.generate_step`, including its asynchronous lookahead. Both the default stream and the dedicated generation stream are explicitly synchronized at request boundaries. A regression test checks that the latter is awaited twice. Both baseline and custom modes use identical prompt tokens, checkpoint, precision, prefill chunk size (512), generation cap, EOS IDs, and fresh caches. Tokenization and text decoding occur outside timing. Model loading is excluded. Stock's queued lookahead work is synchronized and included, even on early EOS; this is a conservative accounting of the actual public generator, not a hand-optimized baseline.

The custom plain loop exposes implementation overhead independently of speculation. The historical V1/V2 engine took argmax directly on logits whereas stock MLX-LM takes argmax after log-probability normalization; finite-precision normalization can change ties. The current engine now applies the pinned stock normalization before argmax. Historical results retain their captured source, and the changed engine has no new GPU parity or timing result yet. The earlier teacher-forced shape probe used direct argmax in both branches; the [new BF16 diagnostic](verification-and-bf16.md) compares both direct and normalized decisions. No custom kernel, target fine-tuning, KV quantization, cross-request prefix reuse, logit processing, or sampling is used.

The optional `fixed8_shadow` control performs a parallel block forward on a cloned cache and an authoritative serial verification on the original cache. It compares block decisions and newly committed K/V values, then emits only serial decisions. It is intentionally slower and is not included in the frozen V2 comparison. Its purpose is to make the numerical gap visible and to measure the cost ceiling of serial replay before designing a shape-stable parallel fix.

## Benchmark interpretation

The authored suite is diagnostic, not a quality benchmark such as MMLU or HumanEval. It contains two calibration prompts and ten evaluation prompts: two each for copying, code editing, extraction, open generation, and reasoning. The evaluation split was constructed before the pilot results. Policy constants were fixed before measurement and were not tuned on evaluation prompts.

Each prompt/repetition is a block with randomized method order; the blocks are also randomized with a recorded seed. Each method receives a discarded 32-token warmup on an independent repetitive prompt. This is not exhaustive shape-specific warmup; per-prompt compilation effects can still enter the first measured repeat. There is one GPU workload at a time. Three repeats reveal some timing variability but do not constitute independent machines or thermal conditions.

The primary metric is emitted token IDs per full generation wall time, including prefill and first token, after loading/tokenization. Also record TTFT, post-first-token throughput, allocator peak memory, acceptance, and per-round costs. Stock TTFT includes its lookahead scheduling. A maximum of 96 output tokens is used in the initial full benchmark; many responses are truncated, so parity covers the measured prefix only.

Aggregate speedup divides sums of per-prompt median elapsed times. Bootstrap intervals resample prompts from this small fixed suite; they are descriptive and not population-level guarantees. Failed parity invalidates a quality-preserving speedup claim. All failed rows and slowdowns stay in the data. Repetition agreement with a stock sequence is also inspectable from the raw IDs.

The first-token-to-last-token metric is not a substitute for end-to-end latency, especially for short generations and large prompts. Allocator peak is not total process RSS or energy. Energy, power mode, background processes, sustained thermals, concurrency, long contexts, sampling correctness, and public task accuracy were not established by this experiment.

## Further work justified by evidence

Before claiming general losslessness in native precision, investigate batch-invariant kernels or a rigorously validated numerical strategy. A heuristic logit-margin gate alone does not bound all future cache effects. Replaying all accepted tokens serially can restore a serial cache but can also erase speedup; measure that explicitly if attempted.

For broader usefulness, add public editing and summarization workloads with longer outputs, adversarial low-overlap inputs, a second target size, and a compatible neural drafter using the same measurement harness. For the controller, compare against stronger adaptive heuristics and examine regret across within-request phase changes. Keep calibration separate from evaluation and retain every failed experiment.
