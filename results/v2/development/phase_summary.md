# Phase-specific round diagnostics

Post-hoc marker boundaries, never supplied to a policy. Rounds crossing marker boundaries are excluded. Round times omit prefill and some outer-loop bookkeeping; do not compare these rates with stock end-to-end throughput. COPY/ORIGINAL are requested sections, not guarantees of actual copying or novelty; see compliance checks in summary.md.

| Mode | Section | Rounds | Accepted / drafted | Cooldown | Probes | Lookup misses |
|---|---|---:|---:|---:|---:|---:|
| adaptive | COPY | 134 | 238 / 440 | 32 | 4 | 30 |
| adaptive | ORIGINAL | 809 | 105 / 656 | 106 | 14 | 564 |
| conservative | COPY | 162 | 210 / 374 | 74 | 4 | 24 |
| conservative | ORIGINAL | 808 | 106 / 596 | 124 | 8 | 552 |
| fixed2 | COPY | 176 | 196 / 270 | 0 | 0 | 40 |
| fixed2 | ORIGINAL | 812 | 102 / 304 | 0 | 0 | 660 |
| fixed4 | COPY | 134 | 238 / 362 | 0 | 0 | 40 |
| fixed4 | ORIGINAL | 802 | 112 / 568 | 0 | 0 | 660 |
| fixed8 | COPY | 106 | 266 / 488 | 0 | 0 | 40 |
| fixed8 | ORIGINAL | 794 | 120 / 1048 | 0 | 0 | 660 |
| heuristic | COPY | 116 | 256 / 348 | 0 | 0 | 40 |
| heuristic | ORIGINAL | 810 | 104 / 306 | 0 | 0 | 660 |
| plain | COPY | 372 | 0 / 0 | 0 | 0 | 0 |
| plain | ORIGINAL | 914 | 0 / 0 | 0 | 0 | 0 |
