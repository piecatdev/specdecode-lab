# Measured results

Warm, batch-one, greedy, original checkpoint values; see metadata for compute dtype. Ratios >1 mean faster.
Speed ratios with failed token parity are diagnostic only and do not establish quality-preserving acceleration.
Timings include GPU synchronization. Aggregate speedup is sum of per-prompt median baseline times / sum of candidate times.
Bootstrap intervals resample prompts (2,000 draws), not independent hardware runs; this small diagnostic suite is not representative of general traffic.

| Mode | End-to-end tok/s | Aggregate speedup | Prompt bootstrap 95% interval | Token parity |
|---|---:|---:|---:|---:|
| adaptive | 32.37 | 1.847x | [1.307, 2.963] | 30/30 |
| fixed2 | 26.45 | 1.509x | [1.173, 1.998] | 30/30 |
| fixed4 | 31.03 | 1.771x | [1.298, 2.662] | 30/30 |
| fixed8 | 31.85 | 1.817x | [1.263, 3.029] | 30/30 |
| plain | 17.54 | 1.001x | [0.944, 1.070] | 30/30 |
| stock | 17.53 | 1.000x | [1.000, 1.000] | 30/30 |

## Per-prompt medians

| Prompt | Mode | Tokens | E2E tok/s | Decode tok/s | TTFT ms | E2E speedup | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| copy_0 | adaptive | 96 | 65.32 | 76.66 | 230.5 | 3.816x | True |
| copy_0 | fixed2 | 96 | 42.71 | 46.86 | 223.3 | 2.496x | True |
| copy_0 | fixed4 | 96 | 55.36 | 63.04 | 227.2 | 3.235x | True |
| copy_0 | fixed8 | 96 | 68.22 | 80.58 | 228.2 | 3.986x | True |
| copy_0 | plain | 96 | 16.41 | 16.87 | 218.2 | 0.959x | True |
| copy_0 | stock | 96 | 17.11 | 17.80 | 272.5 | 1.000x | True |
| copy_1 | adaptive | 96 | 74.88 | 93.95 | 285.3 | 4.557x | True |
| copy_1 | fixed2 | 96 | 33.54 | 36.64 | 280.6 | 2.041x | True |
| copy_1 | fixed4 | 96 | 47.39 | 54.16 | 271.8 | 2.884x | True |
| copy_1 | fixed8 | 96 | 83.66 | 109.45 | 280.9 | 5.091x | True |
| copy_1 | plain | 96 | 17.46 | 18.16 | 268.0 | 1.062x | True |
| copy_1 | stock | 96 | 16.43 | 17.34 | 362.6 | 1.000x | True |
| edit_0 | adaptive | 96 | 49.16 | 55.33 | 240.9 | 2.916x | True |
| edit_0 | fixed2 | 96 | 36.10 | 39.38 | 247.3 | 2.141x | True |
| edit_0 | fixed4 | 96 | 51.98 | 58.95 | 252.6 | 3.083x | True |
| edit_0 | fixed8 | 96 | 55.60 | 63.85 | 238.7 | 3.298x | True |
| edit_0 | plain | 96 | 17.55 | 18.24 | 261.8 | 1.041x | True |
| edit_0 | stock | 96 | 16.86 | 17.58 | 261.3 | 1.000x | True |
| edit_1 | adaptive | 96 | 54.37 | 61.94 | 232.0 | 3.618x | True |
| edit_1 | fixed2 | 96 | 33.58 | 36.37 | 247.0 | 2.234x | True |
| edit_1 | fixed4 | 96 | 52.67 | 59.57 | 227.6 | 3.505x | True |
| edit_1 | fixed8 | 96 | 44.59 | 51.95 | 319.3 | 2.967x | True |
| edit_1 | plain | 96 | 18.81 | 19.52 | 235.2 | 1.252x | True |
| edit_1 | stock | 96 | 15.03 | 15.53 | 268.6 | 1.000x | True |
| extract_0 | adaptive | 96 | 73.80 | 85.33 | 187.5 | 4.129x | True |
| extract_0 | fixed2 | 96 | 43.87 | 47.57 | 186.8 | 2.454x | True |
| extract_0 | fixed4 | 96 | 55.87 | 63.17 | 193.7 | 3.126x | True |
| extract_0 | fixed8 | 96 | 83.47 | 100.29 | 201.0 | 4.670x | True |
| extract_0 | plain | 96 | 15.94 | 16.31 | 197.5 | 0.892x | True |
| extract_0 | stock | 96 | 17.87 | 18.50 | 235.5 | 1.000x | True |
| extract_1 | adaptive | 96 | 76.63 | 89.01 | 185.9 | 4.001x | True |
| extract_1 | fixed2 | 96 | 44.17 | 47.69 | 183.4 | 2.306x | True |
| extract_1 | fixed4 | 96 | 65.37 | 73.96 | 184.1 | 3.412x | True |
| extract_1 | fixed8 | 96 | 89.59 | 107.20 | 185.4 | 4.677x | True |
| extract_1 | plain | 96 | 18.85 | 19.38 | 189.6 | 0.984x | True |
| extract_1 | stock | 96 | 19.16 | 19.82 | 218.1 | 1.000x | True |
| open_0 | adaptive | 96 | 18.66 | 19.02 | 149.9 | 0.975x | True |
| open_0 | fixed2 | 96 | 17.88 | 18.14 | 131.2 | 0.934x | True |
| open_0 | fixed4 | 96 | 20.22 | 20.51 | 115.9 | 1.057x | True |
| open_0 | fixed8 | 96 | 20.05 | 20.36 | 123.4 | 1.047x | True |
| open_0 | plain | 96 | 16.82 | 17.00 | 118.0 | 0.879x | True |
| open_0 | stock | 96 | 19.14 | 19.47 | 141.3 | 1.000x | True |
| open_1 | adaptive | 96 | 17.15 | 17.31 | 112.5 | 0.914x | True |
| open_1 | fixed2 | 96 | 15.24 | 15.49 | 119.3 | 0.813x | True |
| open_1 | fixed4 | 96 | 17.47 | 17.65 | 111.0 | 0.932x | True |
| open_1 | fixed8 | 96 | 14.46 | 14.65 | 153.6 | 0.771x | True |
| open_1 | plain | 96 | 17.89 | 18.09 | 113.7 | 0.954x | True |
| open_1 | stock | 96 | 18.75 | 19.09 | 149.0 | 1.000x | True |
| reason_0 | adaptive | 96 | 19.62 | 19.88 | 117.8 | 1.176x | True |
| reason_0 | fixed2 | 96 | 20.52 | 20.88 | 128.1 | 1.230x | True |
| reason_0 | fixed4 | 96 | 18.38 | 18.60 | 116.3 | 1.102x | True |
| reason_0 | fixed8 | 96 | 18.33 | 18.61 | 129.0 | 1.098x | True |
| reason_0 | plain | 96 | 17.18 | 17.39 | 123.9 | 1.030x | True |
| reason_0 | stock | 96 | 16.69 | 16.98 | 157.9 | 1.000x | True |
| reason_1 | adaptive | 96 | 19.20 | 19.44 | 113.4 | 0.995x | True |
| reason_1 | fixed2 | 96 | 19.38 | 19.64 | 128.2 | 1.004x | True |
| reason_1 | fixed4 | 96 | 19.78 | 20.03 | 110.6 | 1.025x | True |
| reason_1 | fixed8 | 96 | 19.93 | 20.18 | 108.0 | 1.032x | True |
| reason_1 | plain | 96 | 19.04 | 19.27 | 111.1 | 0.986x | True |
| reason_1 | stock | 96 | 19.30 | 19.68 | 146.7 | 1.000x | True |

## Speculation diagnostics

| Mode | Proposed | Accepted | Acceptance | No-draft rounds | Peak allocator GiB |
|---|---:|---:|---:|---:|---:|
| adaptive | 2571 | 1383 | 53.8% | 1098 | 6.24 |
| fixed2 | 1452 | 1095 | 75.4% | 1029 | 6.24 |
| fixed4 | 1998 | 1317 | 65.9% | 1029 | 6.24 |
| fixed8 | 2835 | 1455 | 51.3% | 1029 | 6.24 |
| plain | 0 | 0 | n/a | 2850 | 6.24 |
| stock | 0 | 0 | n/a | 0 | 6.24 |
