# Results index

## Current experiment

- [Tiled verifier](tiled-02/README.md) with a frozen 24-prompt suite, paired timings and a serial committed-cache audit. [Reproduction guide](../docs/tiled-verifier.md).

## Earlier V2 experiments

- [Observed verification costs](analysis-v2/verification-costs.md): descriptive analysis of archived V2 rounds by actual proposal width; [controlled profiler and BF16 diagnostic](../docs/verification-and-bf16.md) require a new GPU run.
- [V2 evaluation](v2/evaluation/summary.md): 240 generations, twelve public-data-derived prompts, five repeats, four frozen methods.
- [V2 development](v2/development/summary.md): 96 generations used for selecting the fixed length and cost-policy configuration.
- [V2 protocol audit](v2/evaluation/protocol-audit.json): completeness, source hashes, disjoint IDs, balanced order, host flags, and frozen selection.
- [Phase diagnostics](v2/evaluation/phase_summary.md): acceptance, ordinary cooldowns, and recovery probes by output section.
- [Findings and interpretation](../docs/v2-findings.md).

The V2 phase pilot and preflight files are development-only instruction tests, not final performance evidence. Their limitations and replacements are recorded in [the pilot note](v2/phase-pilot/README.md) and [protocol](../docs/v2-protocol.md).

## Historical V1

`bf16/`, `fp32/`, `comparison.md`, and the numerical probe preserve the initial 96-token diagnostic experiment. `exploratory/` and the initial pilots preserve superseded timing measurements. Do not mix their aggregate rates with V2.

Each completed run has source snapshots; use those snapshots for historical code, rather than expecting the current engine to match a previous revision. `v1-root-SHA256SUMS` retains the historical root-file fingerprints from V1 and is not a checksum list for the current root source tree. `SHA256SUMS` describes the current delivered artifacts and can be verified from the repository root with `shasum -a 256 -c results/SHA256SUMS`.
