# Tiled verification on Apple Silicon

The two new modes use the unquantized Qwen2.5-1.5B-Instruct checkpoint, greedy decoding, batch size one and ordinary MLX KV caches. Each request starts with an empty cache. Native BF16 and widened FP32 are separate targets. Use the same dtype for the reference and the candidate.

| Mode | Proposal | Target operations |
|---|---|---|
| `stock` | None | Installed MLX-LM generator with asynchronous lookahead |
| `fixed8_wavefront` | Historical lookup, up to 8 | Earlier BF16 Metal MLP and serial-shaped attention projections and head |
| `fixed8` | Historical lookup, up to 8 | Ordinary MLX block forward, used here as an FP32 control |
| `fixed8_tiled` | Same lookup and limit as fixed-8 | Tiled projections throughout the decoder and output head |
| `reuse_tiled` | Variable suffix matches, confirmed edits and provisional predictions | Same tiled projections |
| `reuse_tiled_shadow` | Same proposal policy | Serial decisions and cache, plus a separate tiled forward for every nonempty proposal |

The `_shadow` suffix also works with `fixed8_tiled`. Shadow execution adds a serial replay and comparison overhead. All speed ratios use the direct candidate.

## What recovered the lost performance

### Share weight reads without changing the order of addition

The earlier [BF16 work](bf16-live-probe.md) found that switching Q/K/V or MLP projections to an ordinary block matmul could change cached values. The previous working Metal kernel assigned a separate grid row to each token and covered the MLP only. The new [kernel](../specdecode/tiled.py) uses one SIMD group for two output rows and several positions. Each lane loads four adjacent weights and reuses them across the positions. Each output keeps its own FP32 accumulator, with the same four-column sequence, 128-column stride, fused multiply-adds and descending shuffle reduction as the tested serial GEMV. Q/K/V biases are added before conversion back to the output dtype. In a development probe, adding a bias after BF16 rounding changed 3,701 of 13,824 Q projection entries.

The same operation handles Q, K, V, the attention output, gate, up, down and the tied vocabulary head. The inputs are forced contiguous by MLX's custom kernel interface. Full-width reads require aligned matrix dimensions. Partial tiles duplicate a valid input lane and suppress its store.

* BF16 uses four positions for short blocks and nine otherwise. Eight proposals plus the pending token fit in a single tile.
* FP32 uses five positions and interleaves adjacent threadgroups over the same weight rows in a flattened grid. A first two-dimensional layout cost 141.0 ms at eight proposals on the two calibration prompts. Interleaving brought that median to 51.0 ms over 17 rounds. The ordinary FP32 block cost 56.4 ms in the latter run. These are exploratory round timings.

### Preserve causal attention and rollback

Each layer appends K/V once. Attention reads only the prefix up to the end of its query slice, with causal masking inside each multi-query slice. A larger call can change MLX's reduction order even when projections are identical. The tested implementation uses at most four queries through a total length of 768 and switches to one query per call above that conservative threshold. It keeps the model's RMSNorm, rotary embeddings and SwiGLU. The sampler still computes normalized log probabilities before greedy argmax.

The [engine](../specdecode/engine.py) processes the last emitted token plus the draft, accepts the contiguous matching prefix and emits the target's next token. It trims every rejected position even under optimized Python. A proposed EOS ends the draft just before EOS, so that position is always decided by the target. No cache entry after an emitted EOS is committed. A generation limit always reserves one place for the target decision.

### Spend the extra positions where they help

The [proposal policy](../specdecode/reuse.py) indexes emitted tokens and prompt tokens only. It checks up to eight recent occurrences and a forward occurrence in the prompt, comparing at most eight suffix tokens. A weak match gets up to three proposals, longer matches get seven or fifteen. A copied passage can continue from its current source. A single substitution is tried with a short continuation and learned for the current request only after two following tokens agree. An uninterrupted long match can grow to 26 proposals in BF16. FP32 caps proposals at 14. Both limits include room for a pending position within three large tiles.

When no suffix is reusable, the policy shifts unused predictions from the previous block to propose up to three new positions, filling empty positions with the pending token. For a common one-token suffix it may use a successor predicted on an earlier rejected branch. These hints can be wrong. Their K/V entries are discarded on rejection and every hint must pass a fresh causal verification. There is no auxiliary model, output cache, prompt label or cross-request learning. This extends pure prompt lookup, so the comparison with `fixed8_tiled` measures the whole proposal strategy.

## Run one request

Use the pinned environment and locally downloaded weights from the [setup guide](reproduce.md). For a single request, the following command checks token IDs against stock before printing the answer. Omit `--check` to skip the second generation.

```bash
.venv/bin/python scripts/decode.py --check "Explain why leaves change color in autumn."
```

Keep the model loaded when measuring repeated requests. The first call can include compilation of new Metal specializations.

```python
from mlx_lm import load
from specdecode.engine import run

model, tokenizer = load("models/target")
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Explain why leaves change color in autumn."}],
    tokenize=True, add_generation_prompt=True,
)
result = run(model, prompt, set(tokenizer.eos_token_ids), 192, "reuse_tiled")
print(tokenizer.decode(result["tokens"]))
print(result["tokens_per_second"], result["stop"])
```

## Frozen evaluation and reproduction

The [lock](../benchmarks/tiled-02.lock.json) fixes the model, implementation hashes, [24 new prompts](../benchmarks/tiled-02.jsonl), modes, maximum length, seed, repeat counts and reporting criteria. Each of eight categories has three requests. The long extraction prompt has 1,601 input tokens, exercising multiple prefill chunks. Earlier prompts and exploratory kernel probes were used for development only.

The runner checks the model files, records the source snapshot and warms each mode on an unrelated prompt. It shuffles the paired jobs and rotates a randomized method order per prompt across repeats. Two or three repeats do not cover every permutation of five modes. The timer includes prefill, decoding and synchronization of both streams, including stock lookahead. It excludes model loading, tokenization and host snapshots. No requests are removed on timing or host criteria. The hardware is shared and background GPU activity is unmeasured.

Run these sequentially from the repository root, using fresh directories.

```bash
SPECDECODE_MODEL_TESTS=1 .venv/bin/python -m pytest -q

.venv/bin/python scripts/benchmark.py --balanced --suite benchmarks/tiled-02.jsonl \
  --split evaluation --dtype native --max-tokens 192 --repeats 3 --seed 20261205 \
  --modes stock fixed8_wavefront fixed8_tiled reuse_tiled reuse_tiled_shadow \
  --output results/bf16-diagnostics/repro-tiled-bf16

.venv/bin/python scripts/benchmark.py --balanced --suite benchmarks/tiled-02.jsonl \
  --split evaluation --dtype float32 --max-tokens 192 --repeats 2 --seed 20261205 \
  --modes stock fixed8 fixed8_tiled reuse_tiled reuse_tiled_shadow \
  --output results/bf16-diagnostics/repro-tiled-fp32

for precision in bf16 fp32
do
  directory="results/bf16-diagnostics/repro-tiled-$precision"
  .venv/bin/python scripts/verify_artifacts.py "$directory"
  .venv/bin/python scripts/report_tiled.py "$directory" --lock benchmarks/tiled-02.lock.json
done
```

The [report](../scripts/report_tiled.py) checks snapshot hashes, prompt coverage, timing fields, stop reasons and parity against paired stock token IDs. It checks the direct and shadow proposal schedules and requires an audit at every nonempty proposal. The [shadow](../specdecode/shadow.py) compares byte representations of newly committed keys and values at every layer after rollback. It also checks the immediate predictions through the first rejection or bonus. Ordinary steps do not need a second forward. Separate [integration tests](../tests/test_tiled.py) compare entire logits and active K/V against a serial continuation, then replace a rolled-back suffix.

A speed ratio is summed reference request seconds divided by summed candidate request seconds. The 95% percentile intervals resample paired prompt IDs 20,000 times, preserving all repeats for each sampled ID. The interval describes sensitivity to this prompt mix. A length stop checks only the observed prefix. These tests cover the pinned environment and finite inputs. Other weights, MLX releases, devices and longer contexts need their own parity and performance checks.
