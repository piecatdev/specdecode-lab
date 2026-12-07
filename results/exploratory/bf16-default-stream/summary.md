# Measured results

Warm, batch-one, greedy, original checkpoint values; see metadata for compute dtype. Ratios >1 mean faster.
Speed ratios with failed token parity are diagnostic only and do not establish quality-preserving acceleration.
Timings include GPU synchronization. Aggregate speedup is sum of per-prompt median baseline times / sum of candidate times.
Bootstrap intervals resample prompts (2,000 draws), not independent hardware runs; this small diagnostic suite is not representative of general traffic.

| Mode | End-to-end tok/s | Aggregate speedup | Prompt bootstrap 95% interval | Token parity |
|---|---:|---:|---:|---:|
| adaptive | 65.82 | 1.761x INVALID | [1.291, 2.719] | 27/30 |
| fixed2 | 57.19 | 1.530x INVALID | [1.228, 1.998] | 24/30 |
| fixed4 | 64.44 | 1.724x INVALID | [1.300, 2.503] | 24/30 |
| fixed8 | 69.33 | 1.855x INVALID | [1.327, 2.969] | 24/30 |
| plain | 36.08 | 0.965x | [0.960, 0.972] | 30/30 |
| stock | 37.37 | 1.000x | [1.000, 1.000] | 30/30 |

## Per-prompt medians

| Prompt | Mode | Tokens | E2E tok/s | Decode tok/s | TTFT ms | E2E speedup | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| copy_0 | adaptive | 96 | 123.45 | 153.86 | 160.2 | 3.368x | True |
| copy_0 | fixed2 | 96 | 84.50 | 97.25 | 158.2 | 2.306x | True |
| copy_0 | fixed4 | 96 | 112.70 | 137.32 | 160.0 | 3.075x | True |
| copy_0 | fixed8 | 96 | 129.63 | 163.82 | 158.6 | 3.537x | True |
| copy_0 | plain | 96 | 34.85 | 36.87 | 177.1 | 0.951x | True |
| copy_0 | stock | 96 | 36.65 | 38.85 | 170.6 | 1.000x | True |
| copy_1 | adaptive | 96 | 142.56 | 196.53 | 185.4 | 3.911x | True |
| copy_1 | fixed2 | 96 | 78.79 | 92.77 | 185.0 | 2.162x | True |
| copy_1 | fixed4 | 96 | 100.12 | 122.62 | 184.1 | 2.747x | True |
| copy_1 | fixed8 | 96 | 161.81 | 235.05 | 194.0 | 4.439x | True |
| copy_1 | plain | 96 | 34.97 | 37.07 | 182.8 | 0.959x | True |
| copy_1 | stock | 96 | 36.45 | 38.96 | 196.0 | 1.000x | True |
| edit_0 | adaptive | 96 | 104.99 | 125.96 | 158.8 | 2.829x | True |
| edit_0 | fixed2 | 96 | 79.50 | 90.65 | 159.6 | 2.142x | True |
| edit_0 | fixed4 | 96 | 101.19 | 119.95 | 161.5 | 2.727x | True |
| edit_0 | fixed8 | 96 | 118.31 | 145.78 | 159.2 | 3.188x | True |
| edit_0 | plain | 96 | 35.89 | 37.78 | 160.3 | 0.967x | True |
| edit_0 | stock | 96 | 37.11 | 39.31 | 170.7 | 1.000x | True |
| edit_1 | adaptive | 96 | 103.60 | 125.07 | 171.0 | 2.848x | True |
| edit_1 | fixed2 | 96 | 77.71 | 88.33 | 161.9 | 2.136x | True |
| edit_1 | fixed4 | 96 | 103.45 | 123.79 | 159.5 | 2.844x | True |
| edit_1 | fixed8 | 96 | 116.80 | 145.69 | 162.2 | 3.211x | True |
| edit_1 | plain | 96 | 35.69 | 37.55 | 161.0 | 0.981x | True |
| edit_1 | stock | 96 | 36.37 | 38.47 | 174.0 | 1.000x | True |
| extract_0 | adaptive | 96 | 139.93 | 170.03 | 128.4 | 3.759x | True |
| extract_0 | fixed2 | 96 | 86.54 | 98.02 | 130.5 | 2.325x | True |
| extract_0 | fixed4 | 96 | 121.22 | 144.09 | 130.2 | 3.257x | True |
| extract_0 | fixed8 | 96 | 164.38 | 208.13 | 128.4 | 4.416x | True |
| extract_0 | plain | 96 | 36.08 | 37.53 | 128.2 | 0.969x | True |
| extract_0 | stock | 96 | 37.22 | 38.96 | 141.9 | 1.000x | True |
| extract_1 | adaptive | 96 | 138.27 | 169.95 | 129.0 | 3.720x | True |
| extract_1 | fixed2 | 96 | 88.26 | 98.93 | 127.9 | 2.374x | True |
| extract_1 | fixed4 | 96 | 121.80 | 143.94 | 127.8 | 3.277x | True |
| extract_1 | fixed8 | 96 | 165.16 | 209.86 | 128.9 | 4.443x | True |
| extract_1 | plain | 96 | 35.99 | 37.43 | 129.5 | 0.968x | True |
| extract_1 | stock | 96 | 37.17 | 38.92 | 141.3 | 1.000x | True |
| open_0 | adaptive | 96 | 39.70 | 40.41 | 67.4 | 1.046x | True |
| open_0 | fixed2 | 96 | 40.89 | 41.67 | 67.5 | 1.077x | False |
| open_0 | fixed4 | 96 | 41.77 | 42.58 | 67.4 | 1.100x | False |
| open_0 | fixed8 | 96 | 43.54 | 44.65 | 77.3 | 1.147x | False |
| open_0 | plain | 96 | 37.33 | 37.94 | 67.5 | 0.983x | True |
| open_0 | stock | 96 | 37.96 | 38.79 | 80.0 | 1.000x | True |
| open_1 | adaptive | 96 | 36.81 | 37.39 | 66.7 | 0.964x | True |
| open_1 | fixed2 | 96 | 37.04 | 37.66 | 69.0 | 0.971x | False |
| open_1 | fixed4 | 96 | 37.07 | 37.82 | 74.5 | 0.971x | False |
| open_1 | fixed8 | 96 | 35.88 | 36.42 | 67.1 | 0.940x | False |
| open_1 | plain | 96 | 36.59 | 37.17 | 67.7 | 0.959x | True |
| open_1 | stock | 96 | 38.17 | 39.02 | 81.2 | 1.000x | True |
| reason_0 | adaptive | 96 | 40.71 | 41.68 | 68.6 | 1.067x | True |
| reason_0 | fixed2 | 96 | 40.44 | 41.19 | 69.8 | 1.060x | True |
| reason_0 | fixed4 | 96 | 41.99 | 42.83 | 68.4 | 1.101x | True |
| reason_0 | fixed8 | 96 | 41.08 | 42.16 | 68.2 | 1.077x | True |
| reason_0 | plain | 96 | 36.68 | 37.42 | 78.0 | 0.962x | True |
| reason_0 | stock | 96 | 38.14 | 39.01 | 81.9 | 1.000x | True |
| reason_1 | adaptive | 96 | 37.97 | 38.61 | 67.8 | 0.982x | False |
| reason_1 | fixed2 | 96 | 38.73 | 39.40 | 67.5 | 1.002x | True |
| reason_1 | fixed4 | 96 | 39.08 | 39.78 | 68.3 | 1.011x | True |
| reason_1 | fixed8 | 96 | 38.45 | 39.11 | 67.7 | 0.995x | True |
| reason_1 | plain | 96 | 36.91 | 37.51 | 68.8 | 0.955x | True |
| reason_1 | stock | 96 | 38.66 | 39.52 | 80.6 | 1.000x | True |

## Speculation diagnostics

| Mode | Proposed | Accepted | Acceptance | No-draft rounds | Peak allocator GiB |
|---|---:|---:|---:|---:|---:|
| adaptive | 2649 | 1371 | 51.8% | 1098 | 3.18 |
| fixed2 | 1467 | 1104 | 75.3% | 1011 | 3.18 |
| fixed4 | 2025 | 1326 | 65.5% | 1011 | 3.18 |
| fixed8 | 2790 | 1476 | 52.9% | 1011 | 3.18 |
| plain | 0 | 0 | n/a | 2850 | 3.18 |
| stock | 0 | 0 | n/a | 0 | 3.18 |
