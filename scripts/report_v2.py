"""Paired primary/sensitivity statistics and phase diagnostics from raw v2 runs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import statistics as st
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from specdecode.phase_checks import check_phases


def ratio_and_ci(rows, candidate, reference='stock', draws=2000):
    index={(r['id'],r['repeat'],r['mode']):r for r in rows}
    ids=sorted({r['id'] for r in rows})
    pairs={i:sorted({r['repeat'] for r in rows if r['id']==i and (i,r['repeat'],candidate) in index and (i,r['repeat'],reference) in index}) for i in ids}
    ids=[i for i in ids if pairs[i]]
    if not ids:return None
    def estimate(sample,rng=None):
        numerator=denominator=0.0
        for i in sample:
            reps=rng.choices(pairs[i],k=len(pairs[i])) if rng else pairs[i]
            numerator+=st.median(index[i,j,reference]['seconds'] for j in reps)
            denominator+=st.median(index[i,j,candidate]['seconds'] for j in reps)
        return numerator/denominator
    rng=random.Random(42)
    boot=sorted(estimate(rng.choices(ids,k=len(ids)),rng) for _ in range(draws))
    return {'ratio':estimate(ids),'low':boot[int(draws*.025)],'high':boot[int(draws*.975)-1],'prompts':len(ids),'paired_runs':sum(len(v) for v in pairs.values()),'parity':all(index[i,j,candidate]['token_parity'] and index[i,j,reference]['token_parity'] for i in ids for j in pairs[i])}


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
    meta=json.loads((a.directory/'metadata.json').read_text())
    assert (a.directory/'completed.json').exists(),'Do not report incomplete runs'
    rows=[json.loads(s) for s in (a.directory/'raw.jsonl').read_text().splitlines()]
    blocks=[json.loads(s) for s in (a.directory/'blocks.jsonl').read_text().splitlines()]
    ids=sorted(meta['prompt_tokens']);modes=meta['modes'];summary=[]
    lines=['# V2 '+meta['split']+' results','',
           'Public-data-derived diagnostic workloads; FP32 original weight values, batch one, greedy. Ordinary output cap 256; phase output cap 512. Full elapsed time includes prefill, excludes model loading/tokenization/host telemetry. All primary rows are retained.',
           'Intervals are 2,000 paired hierarchical bootstrap draws over prompts and repeats. Small workload coverage, uncontrolled background GPU activity, and sequential rather than simultaneous comparisons limit inference. Token-parity failures invalidate preservation claims.','',
           f"Completed: {len(rows)} measurements, {len(ids)} prompts, {meta['repeats']} repeats. Clean sentinel/host blocks: {sum(b['clean'] for b in blocks)}/{len(blocks)}. Sentinel drift cutoff: {meta['protocol']['sentinel_drift_limit']:.0%}.",'',
           '| Mode | Aggregate tok/s | Paired speed ratio vs stock [95% interval] | Parity | Length-capped runs |','|---|---:|---|---:|---:|']
    for mode in modes:
        group=[r for r in rows if r['mode']==mode]
        seconds=sum(st.median(r['seconds'] for r in group if r['id']==i) for i in ids)
        tokens=sum(st.median(len(r['tokens']) for r in group if r['id']==i) for i in ids)
        stat=ratio_and_ci(rows,mode)
        record={'mode':mode,'tokens_per_second':tokens/seconds,**stat,'parity_pass':sum(r['token_parity'] for r in group),'runs':len(group)};summary.append(record)
        invalid='' if stat['parity'] else ' INVALID'
        lines.append(f"| {mode} | {tokens/seconds:.2f} | {stat['ratio']:.3f}x [{stat['low']:.3f}, {stat['high']:.3f}]{invalid} | {record['parity_pass']}/{len(group)} | {sum(r['stop']=='length' for r in group)} |")
    lines+=['','## Clean-block sensitivity (does not replace the primary result)','','| Mode | Speed ratio [95% interval] | Prompts | Paired runs |','|---|---|---:|---:|']
    clean=[r for r in rows if r['clean_block']]
    for mode in modes:
        stat=ratio_and_ci(clean,mode)
        if stat:lines.append(f"| {mode} | {stat['ratio']:.3f}x [{stat['low']:.3f}, {stat['high']:.3f}]{' INVALID' if not stat['parity'] else ''} | {stat['prompts']} | {stat['paired_runs']} |")
        else:lines.append(f'| {mode} | No eligible data | 0 | 0 |')
    comparisons={}
    if meta['selection']:
        fixed=meta['selection']['fixed_mode'];adaptive=meta['selection']['adaptive_mode']
        for name,data in [('all',rows),('clean',clean)]:comparisons[name]=ratio_and_ci(data,adaptive,fixed)
        lines+=['','## Frozen adaptive-versus-fixed comparison','']
        for name,stat in comparisons.items():
            if stat:lines.append(f"- {name}: `{adaptive}` / `{fixed}` throughput ratio {stat['ratio']:.3f}x [{stat['low']:.3f}, {stat['high']:.3f}], parity={'PASS' if stat['parity'] else 'FAIL'}, {stat['paired_runs']} pairs across {stat['prompts']} prompts.")
        win=comparisons['all']['parity'] and comparisons['all']['low']>1
        lines.append(f'\nPredeclared superiority criterion met: **{win}**. This criterion does not guarantee no per-prompt regression.')
    lines+=['','## Per-prompt medians and dispersion','','| Prompt | Mode | Median tokens | Median seconds | Time CV | Speed ratio | Parity |','|---|---|---:|---:|---:|---:|---|']
    detail=[]
    for i in ids:
        base=[r for r in rows if r['id']==i and r['mode']=='stock']
        for mode in modes:
            group=[r for r in rows if r['id']==i and r['mode']==mode];times=[r['seconds'] for r in group]
            d={'id':i,'category':group[0]['category'],'mode':mode,'tokens':st.median(len(r['tokens']) for r in group),'median_seconds':st.median(times),
               'time_cv':st.stdev(times)/st.mean(times) if len(times)>1 else 0,'speedup':st.median(r['seconds'] for r in base)/st.median(times),
               'parity':all(r['token_parity'] for r in group),'median_ttft_seconds':st.median(r['ttft_seconds'] for r in group),
               'median_decode_tps':st.median(r['decode_tokens_per_second'] for r in group if r['decode_tokens_per_second'] is not None) if any(r['decode_tokens_per_second'] is not None for r in group) else None}
            detail.append(d)
            lines.append(f"| {i} | {mode} | {d['tokens']:g} | {d['median_seconds']:.3f} | {d['time_cv']:.1%} | {d['speedup']:.3f}x | {d['parity']} |")
    lines+=['','## Category comparisons','','| Category | Mode | Speed ratio vs stock | Parity |','|---|---|---:|---|']
    for category in sorted({r['category'] for r in rows}):
        group=[r for r in rows if r['category']==category]
        for mode in modes:
            stat=ratio_and_ci(group,mode,draws=200)
            lines.append(f"| {category} | {mode} | {stat['ratio']:.3f}x | {stat['parity']} |")
    lines+=['','## Controller cost and fallback accounting','','Counts describe measured rounds, not counterfactual saved time. Probe/exploration seconds count whole rounds with at least one proposal actually verified; they are observed costs, not proven wasted overhead. Zero-proposal rounds can be ordinary fallback or lookup misses. Trace instrumentation is active in every custom mode.','',
            '| Mode | Lookup ms | Controller ms | Explored/probed round s | Cooldown rounds | Lookup misses | Acceptance | Peak GiB |','|---|---:|---:|---:|---:|---:|---:|---:|']
    diag={}
    for mode in modes:
        group=[r for r in rows if r['mode']==mode];tr=[t for r in group for t in r['trace']]
        proposed=sum(t['drafted'] for t in tr);accepted=sum(t['accepted'] for t in tr)
        d={'lookup_seconds':sum(t['lookup_seconds'] for t in tr),'controller_seconds':sum(t['controller_seconds'] for t in tr),
           'exploration_probe_round_seconds':sum(t['seconds'] for t in tr if t['reason'] in ('explore','probe') and t['drafted']>0),
           'cooldown_rounds':sum(t['reason']=='cooldown' for t in tr),'lookup_misses':sum(t['requested']>0 and t['drafted']==0 for t in tr),
           'drafted':proposed,'accepted':accepted,'reasons':dict(Counter(t['reason'] for t in tr))}
        diag[mode]=d
        rate=f'{accepted/proposed:.1%}' if proposed else 'n/a'
        lines.append(f"| {mode} | {d['lookup_seconds']*1000:.1f} | {d['controller_seconds']*1000:.1f} | {d['exploration_probe_round_seconds']:.3f} | {d['cooldown_rounds']} | {d['lookup_misses']} | {rate} | {max(r['peak_memory_bytes'] for r in group)/2**30:.2f} |")
    # Detect markers in baseline output; this checks that a requested phase
    # transition occurred, without pretending a semantic label is known online.
    lines+=['','## Requested phase-switch compliance','','Bracketed or bare headings are recognized. Operational contrast requires >=40 words per section, >=50% source word-5-gram overlap in COPY and <=20% in ORIGINAL. Exact COPY compliance is a separate column. These are lexical proxies, not guarantees of semantic novelty.','',
            '| Prompt | Both markers/order | Exact COPY section | Low-overlap ORIGINAL | Complete contract | Baseline stop reasons |','|---|---|---|---|---|---|']
    suite=[json.loads(s) for s in (a.directory/'source/benchmarks/v2/prompts.jsonl').read_text().splitlines()]
    phase=[]
    for row in suite:
        if row['id'] not in ids or not row['category'].startswith('phase_'):continue
        rr=[r for r in rows if r['id']==row['id'] and r['mode']=='stock'];both=copy=novel=contract=0
        for r in rr:
            checks=check_phases(r['text'],row['prompt'],row['category'])
            both+=checks['ordered_markers'];copy+=checks['exact_copy']
            novel+=checks['original_low_overlap'];contract+=checks['phase_contract_pass']
        phase.append({'id':row['id'],'markers_order_pass':both,'exact_copy_pass':copy,'original_low_overlap_pass':novel,'contract_pass':contract,'runs':len(rr)})
        lines.append(f"| {row['id']} | {both}/{len(rr)} | {copy}/{len(rr)} | {novel}/{len(rr)} | {contract}/{len(rr)} | {dict(Counter(r['stop'] for r in rr))} |")
    lines+=['','Host thermal state is an OS category, not a temperature measurement. CPU load does not establish GPU isolation. No tasks were killed and no power settings were changed. These controls improve observability without guaranteeing a dedicated machine.']
    (a.directory/'summary.md').write_text('\n'.join(lines)+'\n')
    (a.directory/'summary.json').write_text(json.dumps({'modes':summary,'adaptive_fixed':comparisons,'diagnostics':diag,'phase_compliance':phase,'clean_blocks':sum(b['clean'] for b in blocks),'total_blocks':len(blocks)},indent=2)+'\n')
    with (a.directory/'per_prompt.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]));w.writeheader();w.writerows(detail)
    print('\n'.join(lines[:20]))

if __name__=='__main__':main()
