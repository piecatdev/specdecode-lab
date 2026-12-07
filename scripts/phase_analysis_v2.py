"""Post-hoc phase accounting; phase labels never feed the generation policy."""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
from tokenizers import Tokenizer
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from specdecode.phase_checks import sections

p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
rows=[json.loads(s) for s in (a.directory/'raw.jsonl').read_text().splitlines()]
tok=Tokenizer.from_file('models/target/tokenizer.json')
items=[]
for r in rows:
    if not r['category'].startswith('phase_') or not r['trace']:continue
    text=tok.decode(r['tokens'],skip_special_tokens=False)
    parts=sections(text)
    if len(parts)!=2:continue
    order=[name for name,_,_ in parts]
    prefix_lengths=[len(tok.decode(r['tokens'][:i],skip_special_tokens=False)) for i in range(len(r['tokens'])+1)]
    boundaries={name:next((i for i,n in enumerate(prefix_lengths) if n>=start),len(r['tokens'])) for name,start,end in parts}
    upper={name:next((i for i,n in enumerate(prefix_lengths) if n>=end),len(r['tokens'])) for name,start,end in parts}
    groups=defaultdict(list)
    for t in r['trace']:
        start=t['output_start'];end=start+t['emitted']
        # Exclude rounds crossing the next marker; don't split round time
        # between phases using an invented attribution model.
        for n,name in enumerate(order):
            lo=boundaries[name]
            hi=upper[name]
            if start>=lo and end<=hi:groups[name].append(t)
    for name,tr in groups.items():
        proposed=sum(t['drafted'] for t in tr);accepted=sum(t['accepted'] for t in tr)
        items.append({'id':r['id'],'repeat':r['repeat'],'mode':r['mode'],'phase':name,'parity':r['token_parity'],
                      'rounds':len(tr),'requested_lengths':dict(Counter(t['requested'] for t in tr)),
                      'first_draft_token_offset':next((t['output_start']-boundaries[name] for t in tr if t['drafted']>0),None),
                      'first_accepted_token_offset':next((t['output_start']-boundaries[name] for t in tr if t['accepted']>0),None),
                      'ordinary_rounds':sum(t['drafted']==0 for t in tr),'emitted':sum(t['emitted'] for t in tr),'seconds':sum(t['seconds'] for t in tr),
                      'drafted':proposed,'accepted':accepted,'cooldown_rounds':sum(t['reason']=='cooldown' for t in tr),
                      'probe_rounds':sum(t['reason']=='probe' for t in tr),'lookup_misses':sum(t['requested']>0 and t['drafted']==0 for t in tr)})
(a.directory/'phase_rounds.json').write_text(json.dumps(items,indent=2)+'\n')
lines=['# Phase-specific round diagnostics','','Post-hoc marker boundaries, never supplied to a policy. Rounds crossing marker boundaries are excluded. Round times omit prefill and some outer-loop bookkeeping; do not compare these rates with stock end-to-end throughput. COPY/ORIGINAL are requested sections, not guarantees of actual copying or novelty; see compliance checks in summary.md.','',
       '| Mode | Section | Rounds | Accepted / drafted | Cooldown | Probes | Lookup misses |','|---|---|---:|---:|---:|---:|---:|']
for mode in sorted({i['mode'] for i in items}):
    for name in ('COPY','ORIGINAL'):
        group=[i for i in items if i['mode']==mode and i['phase']==name]
        total=lambda key:sum(i[key] for i in group)
        lines.append(f"| {mode} | {name} | {total('rounds')} | {total('accepted')} / {total('drafted')} | {total('cooldown_rounds')} | {total('probe_rounds')} | {total('lookup_misses')} |")
(a.directory/'phase_summary.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
