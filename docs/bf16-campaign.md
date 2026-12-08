# BF16 candidate campaign (exploratory)

Single-repeat timings below are descriptive, not confidence intervals. Each row
is compared only with stock in the same randomized paired run. Cache checks
cover newly committed positions in audited blocks.

| Run / mode | Token parity | Cache mismatches / audited | Sum of request times | Median paired stock speed ratio | Width-8 median cost | Width-8 mean emitted | Break-even cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| shadow-live-01 / stock | 10/10 | — | 25.807 s | 1.000× | — | — | — |
| shadow-live-01 / plain | 10/10 | — | 27.120 s | 0.961× | — | — | — |
| shadow-live-01 / fixed8 | 8/10 | — | 13.954 s | 3.211× | 29.3 ms | 5.27 | 142.3 ms |
| shadow-live-01 / fixed8_shadow | 10/10 | 125/125 | 31.581 s | 0.812× | 162.8 ms | 5.12 | 138.2 ms |
| stable-01 / stock | 10/10 | — | 26.155 s | 1.000× | — | — | — |
| stable-01 / plain | 10/10 | — | 27.374 s | 0.971× | — | — | — |
| stable-01 / fixed8 | 8/10 | — | 13.868 s | 3.188× | 29.3 ms | 5.27 | 136.1 ms |
| stable-01 / fixed8_shadow | 10/10 | 125/125 | 31.658 s | 0.830× | 164.7 ms | 5.12 | 132.1 ms |
| stable-01 / fixed8_stable | 10/10 | — | 37.173 s | 0.665× | 212.0 ms | 5.12 | 132.1 ms |
| stable-01 / fixed8_stable_shadow | 10/10 | 0/125 | 54.727 s | 0.475× | 362.6 ms | 5.12 | 132.1 ms |
| projected-01 / stock | 10/10 | — | 24.308 s | 1.000× | — | — | — |
| projected-01 / plain | 10/10 | — | 24.892 s | 0.976× | — | — | — |
| projected-01 / fixed8 | 8/10 | — | 12.856 s | 3.192× | 27.3 ms | 5.27 | 131.5 ms |
| projected-01 / fixed8_shadow | 10/10 | 125/125 | 29.516 s | 0.821× | 161.4 ms | 5.12 | 127.6 ms |
| projected-01 / fixed8_stable | 10/10 | — | 33.994 s | 0.686× | 202.1 ms | 5.12 | 127.6 ms |
| projected-01 / fixed8_stable_shadow | 10/10 | 0/125 | 50.459 s | 0.477× | 335.9 ms | 5.12 | 127.6 ms |
| projected-01 / fixed8_projected | 8/10 | — | 32.240 s | 0.702× | 186.1 ms | 5.04 | 125.8 ms |
| projected-01 / fixed8_projected_shadow | 10/10 | 118/125 | 48.834 s | 0.492× | 322.1 ms | 5.12 | 127.6 ms |
| wavefront-01 / stock | 10/10 | — | 25.009 s | 1.000× | — | — | — |
| wavefront-01 / plain | 10/10 | — | 25.569 s | 0.977× | — | — | — |
| wavefront-01 / fixed8 | 8/10 | — | 13.148 s | 3.190× | 27.3 ms | 5.27 | 131.6 ms |
| wavefront-01 / fixed8_shadow | 10/10 | 125/125 | 29.942 s | 0.835× | 161.7 ms | 5.12 | 127.7 ms |
| wavefront-01 / fixed8_wavefront | 10/10 | — | 32.945 s | 0.742× | 186.6 ms | 5.12 | 127.7 ms |
| wavefront-01 / fixed8_wavefront_shadow | 10/10 | 0/125 | 50.624 s | 0.494× | 320.7 ms | 5.12 | 127.7 ms |

## Provenance

- `results/bf16-diagnostics/shadow-live-01`: metadata SHA-256 `9820a30f0d7eacb2c67da4cce176a91888215465b89e79759adafe53452dbb86`, raw SHA-256 `a26177debb09f844ea55329125e4635a3032f59daaa579a4e5175dbc4ebc6106`.
- `results/bf16-diagnostics/stable-01`: metadata SHA-256 `e2aa32b0cbca2e267801807fb94e11b75823a8dee1fb4a8b4a7c1cb0374e553e`, raw SHA-256 `578e916cf020f389c08e7d1d0bc186dacdd064e81a497038a6ef98126fc0a3cb`.
- `results/bf16-diagnostics/projected-01`: metadata SHA-256 `a00d295015a5a02f20e5d8388c467307f9cf74f47e6357d1fc6947ea26c0532c`, raw SHA-256 `df2189c2b93e667d7b564293aef4de9be87d3274b71b80c316e817c5b569cfd6`.
- `results/bf16-diagnostics/wavefront-01`: metadata SHA-256 `d82db49ee8405a2cfd0b076f90abd6ccb9c49dea918d1fb7fbf18095692ae899`, raw SHA-256 `b99f79d4eafa268bef024c0489ba0115faff9e767cd69e8a3a35a9c0ae83f366`.

Break-even cost = observed mean emitted tokens in width-8 rounds × median ordinary
target-step cost in that run. It is a rough per-round target, not a predicted
request speedup: prefill, lookup misses, rejection mix and host variation remain.
