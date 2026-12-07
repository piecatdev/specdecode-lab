# Measured results

Warm, batch-one, greedy, original checkpoint values; see metadata for compute dtype. Ratios >1 mean faster.
Speed ratios with failed token parity are diagnostic only and do not establish quality-preserving acceleration.
Timings include GPU synchronization. Aggregate speedup is sum of per-prompt median baseline times / sum of candidate times.
Bootstrap intervals resample prompts (2,000 draws), not independent hardware runs; this small diagnostic suite is not representative of general traffic.

| Mode | End-to-end tok/s | Aggregate speedup | Prompt bootstrap 95% interval | Token parity |
|---|---:|---:|---:|---:|
| adaptive | 60.06 | 1.666x INVALID | [1.066, 3.916] | 1/2 |
| fixed2 | 51.72 | 1.435x INVALID | [1.062, 2.237] | 1/2 |
| fixed4 | 56.68 | 1.572x INVALID | [1.082, 2.926] | 1/2 |
| fixed8 | 62.06 | 1.721x INVALID | [1.077, 4.438] | 1/2 |
| plain | 35.46 | 0.984x | [0.947, 1.023] | 2/2 |
| stock | 36.05 | 1.000x | [1.000, 1.000] | 2/2 |

## Per-prompt medians

| Prompt | Mode | Tokens | E2E tok/s | Decode tok/s | TTFT ms | E2E speedup | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| calibration_copy | adaptive | 96 | 142.75 | 186.85 | 164.1 | 3.916x | True |
| calibration_copy | fixed2 | 96 | 81.55 | 93.52 | 161.4 | 2.237x | True |
| calibration_copy | fixed4 | 96 | 106.66 | 129.48 | 166.3 | 2.926x | True |
| calibration_copy | fixed8 | 96 | 161.77 | 219.35 | 160.3 | 4.438x | True |
| calibration_copy | plain | 96 | 34.50 | 36.41 | 173.3 | 0.947x | True |
| calibration_copy | stock | 96 | 36.45 | 38.73 | 180.5 | 1.000x | True |
| calibration_open | adaptive | 96 | 38.03 | 38.69 | 69.1 | 1.066x | False |
| calibration_open | fixed2 | 96 | 37.86 | 38.54 | 70.4 | 1.062x | False |
| calibration_open | fixed4 | 96 | 38.60 | 39.44 | 78.9 | 1.082x | False |
| calibration_open | fixed8 | 96 | 38.40 | 39.07 | 69.0 | 1.077x | False |
| calibration_open | plain | 96 | 36.47 | 37.02 | 65.8 | 1.023x | True |
| calibration_open | stock | 96 | 35.66 | 36.35 | 79.0 | 1.000x | True |

## Speculation diagnostics

| Mode | Proposed | Accepted | Acceptance | No-draft rounds | Peak allocator GiB |
|---|---:|---:|---:|---:|---:|
| adaptive | 143 | 82 | 57.3% | 87 | 3.13 |
| fixed2 | 84 | 64 | 76.2% | 84 | 3.13 |
| fixed4 | 126 | 75 | 59.5% | 83 | 3.13 |
| fixed8 | 163 | 86 | 52.8% | 83 | 3.13 |
| plain | 0 | 0 | n/a | 190 | 3.13 |
| stock | 0 | 0 | n/a | 0 | 3.13 |
