# Measured results

Warm, batch-one, greedy, original checkpoint values; see metadata for compute dtype. Ratios >1 mean faster.
Speed ratios with failed token parity are diagnostic only and do not establish quality-preserving acceleration.
Timings include GPU synchronization. Aggregate speedup is sum of per-prompt median baseline times / sum of candidate times.
Bootstrap intervals resample prompts (2,000 draws), not independent hardware runs; this small diagnostic suite is not representative of general traffic.

| Mode | End-to-end tok/s | Aggregate speedup | Prompt bootstrap 95% interval | Token parity |
|---|---:|---:|---:|---:|
| adaptive | 31.35 | 1.602x | [0.996, 3.907] | 2/2 |
| fixed2 | 27.51 | 1.406x | [1.044, 2.115] | 2/2 |
| fixed4 | 30.27 | 1.547x | [1.038, 2.950] | 2/2 |
| fixed8 | 33.71 | 1.723x | [1.047, 4.593] | 2/2 |
| plain | 19.16 | 0.979x | [0.968, 0.991] | 2/2 |
| stock | 19.57 | 1.000x | [1.000, 1.000] | 2/2 |

## Per-prompt medians

| Prompt | Mode | Tokens | E2E tok/s | Decode tok/s | TTFT ms | E2E speedup | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| calibration_copy | adaptive | 96 | 75.26 | 91.47 | 237.0 | 3.907x | True |
| calibration_copy | fixed2 | 96 | 40.75 | 45.10 | 249.6 | 2.115x | True |
| calibration_copy | fixed4 | 96 | 56.83 | 65.16 | 231.2 | 2.950x | True |
| calibration_copy | fixed8 | 96 | 88.49 | 111.49 | 232.8 | 4.593x | True |
| calibration_copy | plain | 96 | 18.66 | 19.41 | 251.0 | 0.968x | True |
| calibration_copy | stock | 96 | 19.27 | 20.07 | 250.3 | 1.000x | True |
| calibration_open | adaptive | 96 | 19.80 | 20.06 | 113.4 | 0.996x | True |
| calibration_open | fixed2 | 96 | 20.76 | 21.03 | 106.2 | 1.044x | True |
| calibration_open | fixed4 | 96 | 20.63 | 21.00 | 130.7 | 1.038x | True |
| calibration_open | fixed8 | 96 | 20.82 | 21.11 | 109.4 | 1.047x | True |
| calibration_open | plain | 96 | 19.70 | 19.94 | 108.3 | 0.991x | True |
| calibration_open | stock | 96 | 19.88 | 20.22 | 131.1 | 1.000x | True |

## Speculation diagnostics

| Mode | Proposed | Accepted | Acceptance | No-draft rounds | Peak allocator GiB |
|---|---:|---:|---:|---:|---:|
| adaptive | 143 | 82 | 57.3% | 87 | 6.16 |
| fixed2 | 84 | 64 | 76.2% | 84 | 6.16 |
| fixed4 | 126 | 75 | 59.5% | 83 | 6.16 |
| fixed8 | 163 | 86 | 52.8% | 83 | 6.16 |
| plain | 0 | 0 | n/a | 190 | 6.16 |
| stock | 0 | 0 | n/a | 0 | 6.16 |
