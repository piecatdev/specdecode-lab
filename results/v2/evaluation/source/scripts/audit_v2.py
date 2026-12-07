"""Independent v2 protocol audit, including drift flags and frozen selection."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from specdecode.telemetry import eligible

p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
m=json.loads((a.directory/'metadata.json').read_text())
rows=[json.loads(s) for s in (a.directory/'raw.jsonl').read_text().splitlines()]
blocks=[json.loads(s) for s in (a.directory/'blocks.jsonl').read_text().splitlines()]
assert (a.directory/'completed.json').exists()
expected={(i,r,mode) for i in m['prompt_tokens'] for r in range(m['repeats']) for mode in m['modes']}
assert {(r['id'],r['repeat'],r['mode']) for r in rows}==expected and len(rows)==len(expected)
assert len(blocks)==len(m['prompt_tokens'])*m['repeats']
for name,digest in m['sources_sha256'].items():
    assert hashlib.sha256((a.directory/'source'/name).read_bytes()).hexdigest()==digest,name
assert hashlib.sha256((a.directory/'source/benchmarks/v2/protocol.json').read_bytes()).hexdigest()==m['protocol_sha256']
assert hashlib.sha256((a.directory/'source/benchmarks/v2/prompts.jsonl').read_bytes()).hexdigest()==m['suite_sha256']
suite=list(map(json.loads,(a.directory/'source/benchmarks/v2/prompts.jsonl').read_text().splitlines()))
dev={r['source_id'] for r in suite if r['split']=='development'}
eval_ids={r['source_id'] for r in suite if r['split']=='evaluation'}
assert dev.isdisjoint(eval_ids)
base={(r['id'],r['repeat']):r['tokens'] for r in rows if r['mode']=='stock'}
for row in rows:
    assert len(row['tokens'])<=m['limits'][row['id']]
    assert row['token_parity']==(row['tokens']==base[row['id'],row['repeat']])
    assert row['host_eligible']==(eligible(row['host_before']) and eligible(row['host_after']))
    assert row['source_id'] in (dev if m['split']=='development' else eval_ids)
for b in blocks:
    rr=[r for r in rows if r['block']==b['block']]
    assert len(rr)==len(m['modes']) and {r['mode'] for r in rr}==set(m['modes'])
    first,last=b['sentinel_before'],b['sentinel_after']
    drift=max(first['seconds']/last['seconds'],last['seconds']/first['seconds'])-1
    assert abs(drift-b['drift_fraction'])<1e-12
    clean=drift<=m['protocol']['sentinel_drift_limit'] and first['tokens']==last['tokens'] and all(r['host_eligible'] for r in rr)
    assert clean==b['clean'] and all(r['clean_block']==clean for r in rr)
if m['split']=='evaluation':
    selection=m['selection']
    for name,value in selection['frozen_sources'].items():assert m['sources_sha256'][name]==value
    assert selection['suite_sha256']==m['suite_sha256'] and selection['protocol_sha256']==m['protocol_sha256']
    assert m['modes']==['stock',selection['fixed_mode'],selection['adaptive_mode'],'heuristic']
    # First four repeats must contain each method in every position once.
    for i in m['prompt_tokens']:
        for mode in m['modes']:
            assert Counter(r['order'] for r in rows if r['id']==i and r['mode']==mode and r['repeat']<4)==Counter(range(4))
report={'complete':True,'rows':len(rows),'blocks':len(blocks),'clean_blocks':sum(b['clean'] for b in blocks),
        'source_hashes_match':True,'source_ids_disjoint':True,'host_flags_recomputed':True,
        'balanced_first_four_repeats':m['split']=='evaluation','frozen_selection_verified':m['split']=='evaluation',
        'parity_failures':sum(not r['token_parity'] for r in rows),
        'host_thermal_states':dict(Counter(str(r['host_after']['thermal_state']) for r in rows)),
        'on_ac_all_trials':all(r['host_before']['ac_power'] and r['host_after']['ac_power'] for r in rows)}
(a.directory/'protocol-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
