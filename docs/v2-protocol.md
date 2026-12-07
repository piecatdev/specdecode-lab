# V2: public workloads and a frozen adaptive-policy comparison

This experiment addresses measurement reliability, workload coverage, and the value of adaptation. It does not attempt to fix BF16 numerical parity or introduce another target/drafter. FP32 remains the primary precision so the policy comparison is less confounded by the BF16 divergences found in v1. All weights retain their original numerical values.

## Measurement reliability

The recorded evaluation launch uses `caffeinate -i` to prevent idle sleep only while its child process runs; no persistent power setting is changed. The runner waits for AC power, low-power mode disabled, nominal `NSProcessInfo.thermalState`, and one-minute load divided by logical CPU count no greater than 0.4. It does not kill processes, change power settings, or claim exclusive access to the machine. Host snapshots bracket every timed invocation. The thermal API reports an OS category, not temperature; background GPU use is unmeasured. [Apple thermal-state documentation](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum) defines the categories.

Each mode gets a 64-token repetitive warmup. Each prompt/mode gets a 16-token shape warmup before its first measurement, outside the sentinel bracket. Both MLX default and generation streams are synchronized at timing boundaries. Loading, tokenization, telemetry, cooldown, and warmup are excluded. A one-second cooldown precedes each timed method.

A 32-token stock generation brackets every paired block. A block is flagged if elapsed time changes by more than 10% between the sentinels, their tokens differ, or any trial's before/after host state fails the gate. **All completed blocks remain in the primary analysis.** A sensitivity analysis uses only unflagged blocks and reports coverage. Flags cannot justify deleting inconvenient results.

A seeded initial method permutation is rotated across repeats for each prompt; the four evaluation modes occupy every position during the first four repeats, with one repeated rotation on the fifth. Prompt/repeat block order is independently shuffled by the same recorded RNG. This reduces order bias but does not eliminate dynamic load and thermals.

## Public workload subset

`benchmarks/v2/sources.lock.json` fixes the original Dolly and HumanEval revisions, URLs, and SHA-256 values. `prepare_public_suite.py` deterministically filters and ranks examples by a fixed hash seed. Six development examples and twelve evaluation examples are disjoint by source row/task ID and exact passage hash.

Categories are extraction, summarization, creative writing, code editing, copy-then-original, and original-then-copy. Ordinary tasks use a 256-token cap. Phase tasks use 512. EOS is respected; the caps do not force artificially padded generations. Short extraction outputs may finish much earlier. These are adapted systems workloads, not official HumanEval pass@1 or Dolly quality scores. No dataset or generated code is executed.

The phase instructions request COPY and ORIGINAL sections in opposite orders. Bracketed labels inline and bare labels on their own lines are accepted by the post-hoc parser. Operational contrast requires at least 40 words in each section, at least 50% source word-5-gram overlap in COPY, and at most 20% in ORIGINAL. Exact source-passage inclusion is reported separately. These lexical proxies do not prove semantic novelty, and instruction compliance is not assumed.

An initial development-only inspired-story pilot copied the passage in both sections. Its partial run is retained in `results/v2/phase-pilot/`. Two explicit independent-task formulations were checked on the same two development passages before evaluation. The final protocol 2.2 uses a section sequence and an unrelated task (picnic planning or lunar phases). On development, both operational contrasts occur; one COPY section paraphrases the source and fails strict exact-copy compliance. Candidate preflights and the final post-hoc analysis are retained in `results/v2/phase-preflight*.json`. Source IDs and controller settings were unchanged. The lexical contract and final templates were fixed before any evaluation output was observed.

Marker-based round accounting excludes rounds crossing boundaries. Even a creative-writing instruction can elicit repetitive output; the category is not a guarantee of low overlap. These public data may have appeared in model training.

Dataset-derived text keeps its original licensing and attribution, documented in [NOTICE](../benchmarks/v2/NOTICE.md); the project MIT license applies to project code, not all upstream data.

## Development and selection

Development runs two repeats over eight modes:

- Stock MLX-LM and the custom ordinary loop.
- Fixed draft lengths 2, 4, and 8.
- Original cost controller: benefit margin 5%, cooldown 8 rounds.
- Conservative cost controller: benefit margin 15%, cooldown 16 rounds.
- Acceptance-only heuristic: start at 2; add 2 on full acceptance, halve on zero acceptance, otherwise decrement by 1; clamp to 1–8. No-match rounds do not update this heuristic.

Policy and engine code are frozen before development. No other hyperparameter search is performed. Within the fixed family, and separately within the two cost controllers, select the candidate with the lowest sum of per-prompt median elapsed times **among candidates with complete token parity**. If an entire family fails parity, select its fastest member but explicitly mark the selection exploratory. Never silently omit the failures.

`select_v2.py` accepts only a complete development run. It writes an immutable `selection.lock.json` containing the development data hash, scores, protocol/suite hashes, and frozen engine/policy/telemetry/runner source hashes. Evaluation checks these hashes before running.

## Evaluation and success criterion

Evaluation uses five repeats over twelve prompts and four modes: stock, selected fixed length, selected cost policy, and the acceptance-only heuristic (240 timed generations). The evaluation outputs must not inform code or parameter changes. Any subsequent revision requires a new protocol and a new evaluation set.

The primary comparator for the contribution is the **development-selected fixed length**, not a fixed length chosen after inspecting evaluation scores. The success criterion is full empirical token parity plus a paired hierarchical 95% confidence interval for the adaptive/fixed throughput ratio entirely above one. The report also gives all per-prompt regressions, category behavior, and ordinary-baseline comparisons. A statistically significant aggregate win would not guarantee zero regressions.

Bootstrap draws resample prompts and paired repeats, recompute per-prompt median elapsed times, and take ratios of their sums. There are 2,000 draws and a fixed RNG seed. Both speeds and intervals are invalid as behavior-preservation evidence if outputs differ. This is a small workload sample: intervals do not establish population-wide generality.

## Cost and phase diagnostics

Per-round traces record requested and actual draft length, accepted prefix, emitted tokens, output offset, policy reason, lookup time, verification time, and wall time for controller bookkeeping. Reasons distinguish initial calibration, exploration, exploitation, recovery probes, and cooldown. Probe/exploration round time is an observed cost, not a measured counterfactual loss. A lookup miss is distinct from a policy-selected ordinary step.

`phase_analysis_v2.py` uses output markers only after generation to group rounds by section; labels are never inputs to any controller. Stock has no internal speculative round trace, so section round rates must not be presented as stock-relative end-to-end speedups.

## Reproduction

The original selection lock captures the old engine hash. Since the engine now normalizes greedy logits, the original evaluation command below rejects the current source by design. For an exact historical rerun, use the captured source under `results/v2/evaluation/source/` in an isolated checkout. For a new experiment, rerun development and freeze a new selection, then use an independent evaluation set; the historical evaluation examples have already been observed. The commands below document the original sequence and are not a fresh evaluation protocol for the modified engine.

Use the existing pinned environment and model. From the repository root of the corresponding historical source:

```bash
.venv/bin/python scripts/prepare_public_suite.py
.venv/bin/python -m pytest -q
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/benchmark_v2.py \
  --split development --output results/v2/repro-development
.venv/bin/python scripts/report_v2.py results/v2/repro-development
.venv/bin/python scripts/verify_artifacts.py results/v2/repro-development
.venv/bin/python scripts/audit_v2.py results/v2/repro-development
.venv/bin/python scripts/select_v2.py results/v2/repro-development \
  --output benchmarks/v2/repro-selection.lock.json
HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/benchmark_v2.py \
  --split evaluation --selection benchmarks/v2/repro-selection.lock.json \
  --output results/v2/repro-evaluation
.venv/bin/python scripts/report_v2.py results/v2/repro-evaluation
.venv/bin/python scripts/verify_artifacts.py results/v2/repro-evaluation
.venv/bin/python scripts/audit_v2.py results/v2/repro-evaluation
.venv/bin/python scripts/phase_analysis_v2.py results/v2/repro-evaluation
```

A completed generation run returns status 2 if parity fails; still summarize and audit it. An unmet host gate raises an explicit error and leaves partial evidence. Incomplete runs cannot be used for selection or reporting. Use a fresh output directory for a new run. Historical v1 results remain unchanged and apply to their captured sources, not the current instrumented engine.
