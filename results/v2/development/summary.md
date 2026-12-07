# V2 development results

Public-data-derived diagnostic workloads; FP32 original weight values, batch one, greedy. Ordinary output cap 256; phase output cap 512. Full elapsed time includes prefill, excludes model loading/tokenization/host telemetry. All primary rows are retained.
Intervals are 2,000 paired hierarchical bootstrap draws over prompts and repeats. Small workload coverage, uncontrolled background GPU activity, and sequential rather than simultaneous comparisons limit inference. Token-parity failures invalidate preservation claims.

Completed: 96 measurements, 6 prompts, 2 repeats. Clean sentinel/host blocks: 7/12. Sentinel drift cutoff: 10%.

| Mode | Aggregate tok/s | Paired speed ratio vs stock [95% interval] | Parity | Length-capped runs |
|---|---:|---|---:|---:|
| stock | 20.46 | 1.000x [1.000, 1.000] | 12/12 | 2 |
| plain | 20.50 | 1.002x [0.988, 1.028] | 12/12 | 2 |
| fixed2 | 30.76 | 1.503x [1.281, 1.993] | 12/12 | 2 |
| fixed4 | 34.39 | 1.681x [1.357, 2.521] | 12/12 | 2 |
| fixed8 | 37.22 | 1.819x [1.409, 3.061] | 12/12 | 2 |
| adaptive | 35.73 | 1.746x [1.343, 2.977] | 12/12 | 2 |
| conservative | 34.85 | 1.704x [1.299, 2.923] | 12/12 | 2 |
| heuristic | 35.34 | 1.727x [1.351, 2.772] | 12/12 | 2 |

## Clean-block sensitivity (does not replace the primary result)

| Mode | Speed ratio [95% interval] | Prompts | Paired runs |
|---|---|---:|---:|
| stock | 1.000x [1.000, 1.000] | 5 | 7 |
| plain | 0.993x [0.987, 1.002] | 5 | 7 |
| fixed2 | 1.484x [1.253, 2.081] | 5 | 7 |
| fixed4 | 1.659x [1.320, 2.743] | 5 | 7 |
| fixed8 | 1.800x [1.371, 3.536] | 5 | 7 |
| adaptive | 1.738x [1.314, 3.430] | 5 | 7 |
| conservative | 1.690x [1.259, 3.422] | 5 | 7 |
| heuristic | 1.718x [1.318, 3.226] | 5 | 7 |

## Per-prompt medians and dispersion

| Prompt | Mode | Median tokens | Median seconds | Time CV | Speed ratio | Parity |
|---|---|---:|---:|---:|---:|---|
| code_edit_development_0 | stock | 151 | 7.274 | 0.2% | 1.000x | True |
| code_edit_development_0 | plain | 151 | 7.354 | 0.0% | 0.989x | True |
| code_edit_development_0 | fixed2 | 151 | 3.335 | 0.2% | 2.181x | True |
| code_edit_development_0 | fixed4 | 151 | 2.518 | 0.2% | 2.889x | True |
| code_edit_development_0 | fixed8 | 151 | 1.859 | 0.3% | 3.914x | True |
| code_edit_development_0 | adaptive | 151 | 1.923 | 0.0% | 3.783x | True |
| code_edit_development_0 | conservative | 151 | 1.910 | 0.1% | 3.809x | True |
| code_edit_development_0 | heuristic | 151 | 2.151 | 0.1% | 3.382x | True |
| extraction_development_0 | stock | 65 | 3.257 | 0.2% | 1.000x | True |
| extraction_development_0 | plain | 65 | 3.276 | 0.1% | 0.994x | True |
| extraction_development_0 | fixed2 | 65 | 2.230 | 0.3% | 1.461x | True |
| extraction_development_0 | fixed4 | 65 | 2.087 | 0.6% | 1.561x | True |
| extraction_development_0 | fixed8 | 65 | 1.892 | 0.6% | 1.722x | True |
| extraction_development_0 | adaptive | 65 | 1.948 | 0.9% | 1.672x | True |
| extraction_development_0 | conservative | 65 | 1.956 | 1.1% | 1.665x | True |
| extraction_development_0 | heuristic | 65 | 2.233 | 0.0% | 1.459x | True |
| open_development_0 | stock | 256 | 13.127 | 11.4% | 1.000x | True |
| open_development_0 | plain | 256 | 12.685 | 4.9% | 1.035x | True |
| open_development_0 | fixed2 | 256 | 5.829 | 4.6% | 2.252x | True |
| open_development_0 | fixed4 | 256 | 4.222 | 4.3% | 3.109x | True |
| open_development_0 | fixed8 | 256 | 3.225 | 4.6% | 4.071x | True |
| open_development_0 | adaptive | 256 | 3.229 | 0.2% | 4.066x | True |
| open_development_0 | conservative | 256 | 3.363 | 5.4% | 3.904x | True |
| open_development_0 | heuristic | 256 | 3.464 | 9.4% | 3.790x | True |
| phase_copy_first_development_0 | stock | 463 | 22.265 | 1.7% | 1.000x | True |
| phase_copy_first_development_0 | plain | 463 | 22.259 | 0.0% | 1.000x | True |
| phase_copy_first_development_0 | fixed2 | 463 | 17.300 | 0.4% | 1.287x | True |
| phase_copy_first_development_0 | fixed4 | 463 | 16.266 | 0.2% | 1.369x | True |
| phase_copy_first_development_0 | fixed8 | 463 | 15.741 | 0.3% | 1.414x | True |
| phase_copy_first_development_0 | adaptive | 463 | 16.054 | 0.7% | 1.387x | True |
| phase_copy_first_development_0 | conservative | 463 | 16.282 | 0.9% | 1.367x | True |
| phase_copy_first_development_0 | heuristic | 463 | 16.399 | 2.4% | 1.358x | True |
| phase_open_first_development_0 | stock | 190 | 9.100 | 0.1% | 1.000x | True |
| phase_open_first_development_0 | plain | 190 | 9.212 | 0.1% | 0.988x | True |
| phase_open_first_development_0 | fixed2 | 190 | 7.865 | 0.2% | 1.157x | True |
| phase_open_first_development_0 | fixed4 | 190 | 7.580 | 0.2% | 1.200x | True |
| phase_open_first_development_0 | fixed8 | 190 | 7.366 | 0.3% | 1.236x | True |
| phase_open_first_development_0 | adaptive | 190 | 7.920 | 0.2% | 1.149x | True |
| phase_open_first_development_0 | conservative | 190 | 8.540 | 0.1% | 1.066x | True |
| phase_open_first_development_0 | heuristic | 190 | 7.390 | 0.0% | 1.231x | True |
| summarization_development_0 | stock | 151 | 7.352 | 0.0% | 1.000x | True |
| summarization_development_0 | plain | 151 | 7.449 | 0.4% | 0.987x | True |
| summarization_development_0 | fixed2 | 151 | 4.929 | 0.0% | 1.492x | True |
| summarization_development_0 | fixed4 | 151 | 4.432 | 0.1% | 1.659x | True |
| summarization_development_0 | fixed8 | 151 | 4.201 | 0.1% | 1.750x | True |
| summarization_development_0 | adaptive | 151 | 4.644 | 0.1% | 1.583x | True |
| summarization_development_0 | conservative | 151 | 4.559 | 3.6% | 1.613x | True |
| summarization_development_0 | heuristic | 151 | 4.473 | 0.0% | 1.643x | True |

## Controller cost and fallback accounting

Counts describe measured rounds, not counterfactual saved time. Probe/exploration seconds are observed total round costs, not proven wasted overhead. Zero-proposal rounds can be ordinary fallback or lookup misses. Trace instrumentation is active in every custom mode.

| Mode | Lookup ms | Controller ms | Explored/probed round s | Cooldown rounds | Lookup misses | Acceptance | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | 0.0 | 0.0 | 0.000 | 0 | 0 | n/a | 6.23 |
| plain | 0.7 | 8.0 | 0.000 | 0 | 0 | n/a | 6.23 |
| fixed2 | 7.7 | 5.1 | 0.000 | 0 | 910 | 67.7% | 6.23 |
| fixed4 | 6.6 | 4.1 | 0.000 | 0 | 910 | 53.4% | 6.23 |
| fixed8 | 6.1 | 3.7 | 0.000 | 0 | 910 | 39.0% | 6.23 |
| adaptive | 5.5 | 14.3 | 4.945 | 144 | 772 | 45.9% | 6.23 |
| conservative | 5.3 | 14.5 | 4.652 | 204 | 756 | 46.1% | 6.23 |
| heuristic | 6.8 | 4.1 | 0.000 | 0 | 910 | 64.2% | 6.23 |

## Requested phase-switch compliance

Bracketed or bare headings are recognized. Operational contrast requires >=40 words per section, >=50% source word-5-gram overlap in COPY and <=20% in ORIGINAL. Exact COPY compliance is a separate column. These are lexical proxies, not guarantees of semantic novelty.

| Prompt | Both markers/order | Exact COPY section | Low-overlap ORIGINAL | Complete contract | Baseline stop reasons |
|---|---|---|---|---|---|
| phase_copy_first_development_0 | 2/2 | 2/2 | 2/2 | 2/2 | {'eos': 2} |
| phase_open_first_development_0 | 2/2 | 0/2 | 2/2 | 2/2 | {'eos': 2} |

Host thermal state is an OS category, not a temperature measurement. CPU load does not establish GPU isolation. No tasks were killed and no power settings were changed. These controls improve observability without guaranteeing a dedicated machine.
