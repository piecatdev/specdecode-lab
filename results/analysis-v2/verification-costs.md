# Verification cost by actual proposal width

Source: `results/v2/evaluation/raw.jsonl`. Width is the number of proposals **actually sent** to the target;
the target forward also receives the last committed token (shape = width + 1).
Lookup misses and policy-selected ordinary steps have width zero and are excluded.
Verification time includes materializing predictions; round time also includes lookup,
cache rollback, and output handling, but not full-request prefill. The recorded
round timer ends before the controller's subsequent observation update.

These are observed, selected rounds with different prompt mixes and positions.
Do not interpret differences between widths or modes as causal speedups.
In particular, width 1 in fixed-8 occurs near output caps and is not a representative
one-token baseline. Use `scripts/profile_verification.py` for paired width costs.

| Mode | Actual width | Rounds / prompts | Verify median ms | Round median ms | Accepted / drafted | Emitted / round | Verify ms / emitted |
|---|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 1 | 5 / 1 | 59.37 | 59.42 | 0/5 (0.0%) | 1.00 | 67.24 |
| adaptive | 2 | 206 / 12 | 55.51 | 55.55 | 185/412 (44.9%) | 1.90 | 30.51 |
| adaptive | 4 | 196 / 12 | 56.38 | 56.42 | 267/784 (34.1%) | 2.35 | 25.14 |
| adaptive | 8 | 1167 / 12 | 58.55 | 58.60 | 4365/9336 (46.8%) | 4.72 | 12.70 |
| fixed8 | 1 | 5 / 1 | 58.29 | 58.33 | 0/5 (0.0%) | 1.00 | 64.13 |
| fixed8 | 2 | 5 / 1 | 59.65 | 59.69 | 0/10 (0.0%) | 1.00 | 62.16 |
| fixed8 | 4 | 5 / 1 | 59.62 | 59.66 | 0/20 (0.0%) | 1.00 | 58.35 |
| fixed8 | 8 | 1545 / 12 | 58.78 | 58.81 | 5010/12360 (40.5%) | 4.22 | 14.37 |
| heuristic | 1 | 575 / 12 | 55.47 | 55.50 | 215/575 (37.4%) | 1.37 | 42.10 |
| heuristic | 2 | 180 / 12 | 55.64 | 55.67 | 190/360 (52.8%) | 2.06 | 27.97 |
| heuristic | 4 | 135 / 9 | 56.78 | 56.80 | 395/540 (73.1%) | 3.93 | 14.95 |
| heuristic | 8 | 340 / 8 | 59.45 | 59.49 | 2350/2720 (86.4%) | 7.85 | 7.85 |

The final ratio accounts only for measured verifier time, not total latency.
