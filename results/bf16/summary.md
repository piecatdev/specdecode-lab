# Measured results

Warm, batch-one, greedy, original checkpoint values; see metadata for compute dtype. Ratios >1 mean faster.
Speed ratios with failed token parity are diagnostic only and do not establish quality-preserving acceleration.
Timings include GPU synchronization. Aggregate speedup is sum of per-prompt median baseline times / sum of candidate times.
Bootstrap intervals resample prompts (2,000 draws), not independent hardware runs; this small diagnostic suite is not representative of general traffic.

| Mode | End-to-end tok/s | Aggregate speedup | Prompt bootstrap 95% interval | Token parity |
|---|---:|---:|---:|---:|
| adaptive | 55.48 | 1.698x INVALID | [1.277, 2.513] | 27/30 |
| fixed2 | 48.74 | 1.492x INVALID | [1.225, 1.896] | 24/30 |
| fixed4 | 55.40 | 1.696x INVALID | [1.295, 2.456] | 24/30 |
| fixed8 | 59.78 | 1.830x INVALID | [1.349, 2.847] | 24/30 |
| plain | 32.03 | 0.980x | [0.925, 1.040] | 30/30 |
| stock | 32.67 | 1.000x | [1.000, 1.000] | 30/30 |

## Per-prompt medians

| Prompt | Mode | Tokens | E2E tok/s | Decode tok/s | TTFT ms | E2E speedup | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| copy_0 | adaptive | 96 | 111.34 | 137.50 | 176.1 | 3.220x | True |
| copy_0 | fixed2 | 96 | 69.72 | 79.30 | 179.1 | 2.016x | True |
| copy_0 | fixed4 | 96 | 99.17 | 118.73 | 167.9 | 2.868x | True |
| copy_0 | fixed8 | 96 | 118.01 | 147.17 | 170.2 | 3.412x | True |
| copy_0 | plain | 96 | 32.92 | 34.51 | 178.7 | 0.952x | True |
| copy_0 | stock | 96 | 34.58 | 36.52 | 176.6 | 1.000x | True |
| copy_1 | adaptive | 96 | 106.20 | 143.78 | 237.1 | 3.037x | True |
| copy_1 | fixed2 | 96 | 68.79 | 78.75 | 189.3 | 1.967x | True |
| copy_1 | fixed4 | 96 | 92.88 | 113.79 | 202.8 | 2.656x | True |
| copy_1 | fixed8 | 96 | 127.41 | 171.32 | 215.4 | 3.644x | True |
| copy_1 | plain | 96 | 31.34 | 33.04 | 188.8 | 0.896x | True |
| copy_1 | stock | 96 | 34.96 | 37.30 | 198.8 | 1.000x | True |
| edit_0 | adaptive | 96 | 87.11 | 103.05 | 166.2 | 2.648x | True |
| edit_0 | fixed2 | 96 | 70.51 | 80.53 | 189.6 | 2.143x | True |
| edit_0 | fixed4 | 96 | 94.93 | 112.78 | 169.0 | 2.885x | True |
| edit_0 | fixed8 | 96 | 101.08 | 123.34 | 179.5 | 3.072x | True |
| edit_0 | plain | 96 | 30.51 | 31.95 | 173.5 | 0.927x | True |
| edit_0 | stock | 96 | 32.90 | 34.75 | 183.8 | 1.000x | True |
| edit_1 | adaptive | 96 | 89.96 | 106.56 | 175.6 | 2.614x | True |
| edit_1 | fixed2 | 96 | 68.32 | 77.13 | 173.4 | 1.985x | True |
| edit_1 | fixed4 | 96 | 90.80 | 108.16 | 178.9 | 2.638x | True |
| edit_1 | fixed8 | 96 | 105.62 | 129.26 | 169.5 | 3.069x | True |
| edit_1 | plain | 96 | 29.69 | 31.02 | 167.7 | 0.862x | True |
| edit_1 | stock | 96 | 34.42 | 36.41 | 179.5 | 1.000x | True |
| extract_0 | adaptive | 96 | 127.07 | 152.30 | 131.7 | 3.652x | True |
| extract_0 | fixed2 | 96 | 74.20 | 82.07 | 134.9 | 2.132x | True |
| extract_0 | fixed4 | 96 | 114.17 | 135.10 | 137.7 | 3.281x | True |
| extract_0 | fixed8 | 96 | 141.42 | 177.35 | 140.0 | 4.064x | True |
| extract_0 | plain | 96 | 31.60 | 32.80 | 133.3 | 0.908x | True |
| extract_0 | stock | 96 | 34.80 | 36.36 | 146.2 | 1.000x | True |
| extract_1 | adaptive | 96 | 114.04 | 135.12 | 140.4 | 3.720x | True |
| extract_1 | fixed2 | 96 | 80.08 | 89.65 | 143.4 | 2.612x | True |
| extract_1 | fixed4 | 96 | 102.80 | 119.77 | 140.7 | 3.354x | True |
| extract_1 | fixed8 | 96 | 148.36 | 183.23 | 143.2 | 4.840x | True |
| extract_1 | plain | 96 | 31.00 | 32.16 | 144.3 | 1.011x | True |
| extract_1 | stock | 96 | 30.65 | 31.94 | 157.8 | 1.000x | True |
| open_0 | adaptive | 96 | 35.65 | 36.22 | 73.2 | 1.237x | True |
| open_0 | fixed2 | 96 | 32.61 | 33.05 | 77.5 | 1.132x | False |
| open_0 | fixed4 | 96 | 31.54 | 32.15 | 88.4 | 1.095x | False |
| open_0 | fixed8 | 96 | 37.16 | 37.86 | 82.5 | 1.290x | False |
| open_0 | plain | 96 | 32.79 | 33.25 | 70.8 | 1.138x | True |
| open_0 | stock | 96 | 28.81 | 29.47 | 108.2 | 1.000x | True |
| open_1 | adaptive | 96 | 28.29 | 28.76 | 90.0 | 1.011x | True |
| open_1 | fixed2 | 96 | 28.03 | 28.50 | 91.7 | 1.001x | False |
| open_1 | fixed4 | 96 | 28.14 | 28.45 | 72.1 | 1.005x | False |
| open_1 | fixed8 | 96 | 28.36 | 28.85 | 91.3 | 1.013x | False |
| open_1 | plain | 96 | 32.03 | 32.55 | 81.1 | 1.144x | True |
| open_1 | stock | 96 | 27.99 | 28.60 | 108.1 | 1.000x | True |
| reason_0 | adaptive | 96 | 35.88 | 36.46 | 69.9 | 0.997x | True |
| reason_0 | fixed2 | 96 | 39.07 | 39.89 | 75.5 | 1.085x | True |
| reason_0 | fixed4 | 96 | 40.54 | 41.44 | 84.1 | 1.126x | True |
| reason_0 | fixed8 | 96 | 38.52 | 39.42 | 82.0 | 1.070x | True |
| reason_0 | plain | 96 | 34.11 | 34.60 | 68.3 | 0.948x | True |
| reason_0 | stock | 96 | 36.00 | 37.10 | 99.0 | 1.000x | True |
| reason_1 | adaptive | 96 | 31.91 | 32.38 | 74.7 | 0.944x | False |
| reason_1 | fixed2 | 96 | 33.85 | 34.35 | 74.6 | 1.001x | True |
| reason_1 | fixed4 | 96 | 36.07 | 36.72 | 74.9 | 1.067x | True |
| reason_1 | fixed8 | 96 | 33.72 | 34.17 | 69.5 | 0.997x | True |
| reason_1 | plain | 96 | 35.04 | 35.62 | 73.2 | 1.036x | True |
| reason_1 | stock | 96 | 33.81 | 34.78 | 92.2 | 1.000x | True |

## Speculation diagnostics

| Mode | Proposed | Accepted | Acceptance | No-draft rounds | Peak allocator GiB |
|---|---:|---:|---:|---:|---:|
| adaptive | 2632 | 1369 | 52.0% | 1098 | 3.18 |
| fixed2 | 1467 | 1104 | 75.3% | 1011 | 3.18 |
| fixed4 | 2025 | 1326 | 65.5% | 1011 | 3.18 |
| fixed8 | 2790 | 1476 | 52.9% | 1011 | 3.18 |
| plain | 0 | 0 | n/a | 2850 | 3.18 |
| stock | 0 | 0 | n/a | 0 | 3.18 |
