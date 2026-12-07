# V2 evaluation results

Public-data-derived diagnostic workloads; FP32 original weight values, batch one, greedy. Ordinary output cap 256; phase output cap 512. Full elapsed time includes prefill, excludes model loading/tokenization/host telemetry. All primary rows are retained.
Intervals are 2,000 paired hierarchical bootstrap draws over prompts and repeats. Small workload coverage, uncontrolled background GPU activity, and sequential rather than simultaneous comparisons limit inference. Token-parity failures invalidate preservation claims.

Completed: 240 measurements, 12 prompts, 5 repeats. Clean sentinel/host blocks: 47/60. Sentinel drift cutoff: 10%.

| Mode | Aggregate tok/s | Paired speed ratio vs stock [95% interval] | Parity | Length-capped runs |
|---|---:|---|---:|---:|
| stock | 19.18 | 1.000x [1.000, 1.000] | 60/60 | 15 |
| fixed8 | 29.51 | 1.539x [1.309, 2.005] | 60/60 | 15 |
| adaptive | 29.05 | 1.515x [1.290, 1.954] | 60/60 | 15 |
| heuristic | 28.07 | 1.464x [1.262, 1.906] | 60/60 | 15 |

## Clean-block sensitivity (does not replace the primary result)

| Mode | Speed ratio [95% interval] | Prompts | Paired runs |
|---|---|---:|---:|
| stock | 1.000x [1.000, 1.000] | 12 | 47 |
| fixed8 | 1.542x [1.314, 2.008] | 12 | 47 |
| adaptive | 1.517x [1.297, 1.951] | 12 | 47 |
| heuristic | 1.485x [1.279, 1.921] | 12 | 47 |

## Frozen adaptive-versus-fixed comparison

- all: `adaptive` / `fixed8` throughput ratio 0.984x [0.952, 1.011], parity=PASS, 60 pairs across 12 prompts.
- clean: `adaptive` / `fixed8` throughput ratio 0.984x [0.949, 1.008], parity=PASS, 47 pairs across 12 prompts.

Predeclared superiority criterion met: **False**. This criterion does not guarantee no per-prompt regression.

## Per-prompt medians and dispersion

| Prompt | Mode | Median tokens | Median seconds | Time CV | Speed ratio | Parity |
|---|---|---:|---:|---:|---:|---|
| code_edit_evaluation_1 | stock | 146 | 7.636 | 5.8% | 1.000x | True |
| code_edit_evaluation_1 | fixed8 | 146 | 3.547 | 8.4% | 2.153x | True |
| code_edit_evaluation_1 | adaptive | 146 | 3.625 | 5.2% | 2.107x | True |
| code_edit_evaluation_1 | heuristic | 146 | 3.828 | 5.5% | 1.995x | True |
| code_edit_evaluation_2 | stock | 256 | 13.424 | 4.5% | 1.000x | True |
| code_edit_evaluation_2 | fixed8 | 256 | 2.823 | 4.8% | 4.755x | True |
| code_edit_evaluation_2 | adaptive | 256 | 3.013 | 6.3% | 4.455x | True |
| code_edit_evaluation_2 | heuristic | 256 | 3.107 | 5.0% | 4.320x | True |
| extraction_evaluation_1 | stock | 24 | 1.522 | 5.3% | 1.000x | True |
| extraction_evaluation_1 | fixed8 | 24 | 0.732 | 6.7% | 2.080x | True |
| extraction_evaluation_1 | adaptive | 24 | 0.835 | 7.9% | 1.822x | True |
| extraction_evaluation_1 | heuristic | 24 | 0.900 | 3.0% | 1.692x | True |
| extraction_evaluation_2 | stock | 14 | 0.971 | 5.9% | 1.000x | True |
| extraction_evaluation_2 | fixed8 | 14 | 0.705 | 9.0% | 1.377x | True |
| extraction_evaluation_2 | adaptive | 14 | 0.793 | 24.4% | 1.224x | True |
| extraction_evaluation_2 | heuristic | 14 | 0.745 | 12.0% | 1.303x | True |
| open_evaluation_1 | stock | 181 | 8.624 | 3.0% | 1.000x | True |
| open_evaluation_1 | fixed8 | 181 | 8.374 | 5.5% | 1.030x | True |
| open_evaluation_1 | adaptive | 181 | 8.420 | 4.6% | 1.024x | True |
| open_evaluation_1 | heuristic | 181 | 8.419 | 5.0% | 1.024x | True |
| open_evaluation_2 | stock | 256 | 13.122 | 11.6% | 1.000x | True |
| open_evaluation_2 | fixed8 | 256 | 11.817 | 7.5% | 1.110x | True |
| open_evaluation_2 | adaptive | 256 | 11.921 | 7.6% | 1.101x | True |
| open_evaluation_2 | heuristic | 256 | 11.932 | 14.5% | 1.100x | True |
| phase_copy_first_evaluation_1 | stock | 512 | 27.439 | 6.7% | 1.000x | True |
| phase_copy_first_evaluation_1 | fixed8 | 512 | 21.302 | 8.6% | 1.288x | True |
| phase_copy_first_evaluation_1 | adaptive | 512 | 21.222 | 8.4% | 1.293x | True |
| phase_copy_first_evaluation_1 | heuristic | 512 | 22.898 | 12.0% | 1.198x | True |
| phase_copy_first_evaluation_2 | stock | 438 | 22.711 | 4.0% | 1.000x | True |
| phase_copy_first_evaluation_2 | fixed8 | 438 | 16.477 | 1.8% | 1.378x | True |
| phase_copy_first_evaluation_2 | adaptive | 438 | 16.632 | 2.1% | 1.365x | True |
| phase_copy_first_evaluation_2 | heuristic | 438 | 16.683 | 2.0% | 1.361x | True |
| phase_open_first_evaluation_1 | stock | 213 | 11.162 | 12.3% | 1.000x | True |
| phase_open_first_evaluation_1 | fixed8 | 213 | 7.226 | 8.7% | 1.545x | True |
| phase_open_first_evaluation_1 | adaptive | 213 | 7.414 | 5.8% | 1.506x | True |
| phase_open_first_evaluation_1 | heuristic | 213 | 7.507 | 6.3% | 1.487x | True |
| phase_open_first_evaluation_2 | stock | 244 | 12.638 | 8.6% | 1.000x | True |
| phase_open_first_evaluation_2 | fixed8 | 244 | 6.957 | 16.6% | 1.817x | True |
| phase_open_first_evaluation_2 | adaptive | 244 | 7.010 | 12.8% | 1.803x | True |
| phase_open_first_evaluation_2 | heuristic | 244 | 7.024 | 7.0% | 1.799x | True |
| summarization_evaluation_1 | stock | 131 | 6.960 | 5.1% | 1.000x | True |
| summarization_evaluation_1 | fixed8 | 131 | 3.811 | 2.5% | 1.826x | True |
| summarization_evaluation_1 | adaptive | 131 | 3.935 | 3.6% | 1.769x | True |
| summarization_evaluation_1 | heuristic | 131 | 4.264 | 5.5% | 1.632x | True |
| summarization_evaluation_2 | stock | 164 | 8.267 | 16.5% | 1.000x | True |
| summarization_evaluation_2 | fixed8 | 164 | 3.628 | 10.3% | 2.279x | True |
| summarization_evaluation_2 | adaptive | 164 | 3.962 | 10.3% | 2.086x | True |
| summarization_evaluation_2 | heuristic | 164 | 4.568 | 16.3% | 1.810x | True |

## Category comparisons

| Category | Mode | Speed ratio vs stock | Parity |
|---|---|---:|---|
| code_edit | stock | 1.000x | True |
| code_edit | fixed8 | 3.306x | True |
| code_edit | adaptive | 3.173x | True |
| code_edit | heuristic | 3.036x | True |
| extraction | stock | 1.000x | True |
| extraction | fixed8 | 1.735x | True |
| extraction | adaptive | 1.531x | True |
| extraction | heuristic | 1.515x | True |
| open | stock | 1.000x | True |
| open | fixed8 | 1.077x | True |
| open | adaptive | 1.069x | True |
| open | heuristic | 1.069x | True |
| phase_copy_first | stock | 1.000x | True |
| phase_copy_first | fixed8 | 1.327x | True |
| phase_copy_first | adaptive | 1.325x | True |
| phase_copy_first | heuristic | 1.267x | True |
| phase_open_first | stock | 1.000x | True |
| phase_open_first | fixed8 | 1.678x | True |
| phase_open_first | adaptive | 1.650x | True |
| phase_open_first | heuristic | 1.638x | True |
| summarization | stock | 1.000x | True |
| summarization | fixed8 | 2.047x | True |
| summarization | adaptive | 1.928x | True |
| summarization | heuristic | 1.724x | True |

## Controller cost and fallback accounting

Counts describe measured rounds, not counterfactual saved time. Probe/exploration seconds count whole rounds with at least one proposal actually verified; they are observed costs, not proven wasted overhead. Zero-proposal rounds can be ordinary fallback or lookup misses. Trace instrumentation is active in every custom mode.

| Mode | Lookup ms | Controller ms | Explored/probed round s | Cooldown rounds | Lookup misses | Acceptance | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | 0.0 | 0.0 | 0.000 | 0 | 0 | n/a | 6.22 |
| fixed8 | 37.2 | 35.8 | 0.000 | 0 | 6235 | 40.3% | 6.22 |
| adaptive | 30.4 | 123.5 | 11.450 | 469 | 5711 | 45.6% | 6.22 |
| heuristic | 41.7 | 27.8 | 0.000 | 0 | 6235 | 65.1% | 6.22 |

## Requested phase-switch compliance

Bracketed or bare headings are recognized. Operational contrast requires >=40 words per section, >=50% source word-5-gram overlap in COPY and <=20% in ORIGINAL. Exact COPY compliance is a separate column. These are lexical proxies, not guarantees of semantic novelty.

| Prompt | Both markers/order | Exact COPY section | Low-overlap ORIGINAL | Complete contract | Baseline stop reasons |
|---|---|---|---|---|---|
| phase_copy_first_evaluation_1 | 5/5 | 5/5 | 5/5 | 5/5 | {'length': 5} |
| phase_copy_first_evaluation_2 | 5/5 | 5/5 | 5/5 | 5/5 | {'eos': 5} |
| phase_open_first_evaluation_1 | 5/5 | 0/5 | 5/5 | 5/5 | {'eos': 5} |
| phase_open_first_evaluation_2 | 5/5 | 5/5 | 5/5 | 5/5 | {'eos': 5} |

Host thermal state is an OS category, not a temperature measurement. CPU load does not establish GPU isolation. No tasks were killed and no power settings were changed. These controls improve observability without guaranteeing a dedicated machine.
