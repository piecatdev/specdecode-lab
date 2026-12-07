"""Summarize paired timings without discarding parity failures or regressions."""
import argparse
import csv
import json
from pathlib import Path
import random
import statistics as st


def main():
    p = argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    a=p.parse_args()
    rows=[json.loads(s) for s in (a.directory/'raw.jsonl').read_text().splitlines()]
    modes=list(dict.fromkeys(r['mode'] for r in rows))
    ids=sorted({r['id'] for r in rows})
    med={}
    for id in ids:
        for mode in modes:
            rr=[r for r in rows if r['id']==id and r['mode']==mode]
            med[id,mode]={'seconds':st.median(r['seconds'] for r in rr),
                          'tokens':st.median(len(r['tokens']) for r in rr),
                          'ttft':st.median(r['ttft_seconds'] for r in rr),
                          'decode_tps':st.median(r['decode_tokens_per_second'] for r in rr if r['decode_tokens_per_second'] is not None) if any(r['decode_tokens_per_second'] is not None for r in rr) else None,
                          'parity':all(r['token_parity'] for r in rr),
                          'category':rr[0]['category']}
    lines=['# Measured results', '', 'Warm, batch-one, greedy, original checkpoint values; see metadata for compute dtype. Ratios >1 mean faster.',
           'Speed ratios with failed token parity are diagnostic only and do not establish quality-preserving acceleration.',
           'Timings include GPU synchronization. Aggregate speedup is sum of per-prompt median baseline times / sum of candidate times.',
           'Bootstrap intervals resample prompts (2,000 draws), not independent hardware runs; this small diagnostic suite is not representative of general traffic.', '',
           '| Mode | End-to-end tok/s | Aggregate speedup | Prompt bootstrap 95% interval | Token parity |',
           '|---|---:|---:|---:|---:|']
    summary=[]
    for mode in sorted(modes):
        def ratio(sample):
            return sum(med[i,'stock']['seconds'] for i in sample)/sum(med[i,mode]['seconds'] for i in sample)
        rng=random.Random(42)
        boot=sorted(ratio(rng.choices(ids,k=len(ids))) for _ in range(2000))
        rr=[r for r in rows if r['mode']==mode]
        record={'mode':mode,'tps':sum(med[i,mode]['tokens'] for i in ids)/sum(med[i,mode]['seconds'] for i in ids),
                'speedup':ratio(ids),'ci_low':boot[49],'ci_high':boot[1949],
                'parity_pass':sum(r['token_parity'] for r in rr),'runs':len(rr)}
        summary.append(record)
        lines.append(f"| {mode} | {record['tps']:.2f} | {record['speedup']:.3f}x{' INVALID' if record['parity_pass'] < len(rr) else ''} | [{boot[49]:.3f}, {boot[1949]:.3f}] | {record['parity_pass']}/{len(rr)} |")
    lines+=['','## Per-prompt medians','','| Prompt | Mode | Tokens | E2E tok/s | Decode tok/s | TTFT ms | E2E speedup | Parity |','|---|---|---:|---:|---:|---:|---:|---|']
    detail=[]
    for id in ids:
        for mode in sorted(modes):
            m=med[id,mode]
            speed=med[id,'stock']['seconds']/m['seconds']
            detail.append(dict(id=id,mode=mode,**m,speedup=speed))
            dt='n/a' if m['decode_tps'] is None else f"{m['decode_tps']:.2f}"
            lines.append(f"| {id} | {mode} | {m['tokens']:g} | {m['tokens']/m['seconds']:.2f} | {dt} | {m['ttft']*1000:.1f} | {speed:.3f}x | {m['parity']} |")
    lines+=['','## Speculation diagnostics','','| Mode | Proposed | Accepted | Acceptance | No-draft rounds | Peak allocator GiB |','|---|---:|---:|---:|---:|---:|']
    for mode in sorted(modes):
        rr=[r for r in rows if r['mode']==mode]
        tr=[t for r in rr for t in r['trace']]
        drafted=sum(t['drafted'] for t in tr)
        accepted=sum(t['accepted'] for t in tr)
        rate=f'{accepted/drafted:.1%}' if drafted else 'n/a'
        lines.append(f"| {mode} | {drafted} | {accepted} | {rate} | {sum(t['drafted']==0 for t in tr)} | {max(r['peak_memory_bytes'] for r in rr)/2**30:.2f} |")
    (a.directory/'summary.md').write_text('\n'.join(lines)+'\n')
    (a.directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (a.directory/'per_prompt.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]))
        w.writeheader(); w.writerows(detail)
    print('\n'.join(lines[:12]))

if __name__=='__main__':
    main()
