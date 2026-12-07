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
