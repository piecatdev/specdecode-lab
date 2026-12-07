"""Independently audit run completeness, provenance, and recorded token parity."""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('directory',type=Path)
a=p.parse_args()
m=json.loads((a.directory/'metadata.json').read_text())
rows=[json.loads(s) for s in (a.directory/'raw.jsonl').read_text().splitlines()]
expected={(id,rep,mode) for id in m['prompt_tokens'] for rep in range(m['repeats']) for mode in m['modes']}
observed={(r['id'],r['repeat'],r['mode']) for r in rows}
assert len(rows)==len(observed), 'Duplicate rows'
assert observed==expected, 'Incomplete or unexpected run rows'
for name,digest in m['sources_sha256'].items():
    path=a.directory/'source'/name
    assert path.exists(), f'Missing source snapshot: {name}'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, f'Source changed: {name}'
base={(r['id'],r['repeat']):r['tokens'] for r in rows if r['mode']=='stock'}
failed=[]
for r in rows:
    eq=r['tokens']==base[r['id'],r['repeat']]
    assert r['token_parity']==eq, 'Incorrect parity flag'
    assert 0<len(r['tokens'])<=m['max_tokens']
    assert r['seconds']>=r['ttft_seconds']>=0
    if not eq:
        failed.append([r['id'],r['repeat'],r['mode']])
stock_repeat_consistent=all(len({tuple(base[id,rep]) for rep in range(m['repeats'])})==1 for id in m['prompt_tokens'])
repeat_consistent={mode:all(len({tuple(r['tokens']) for r in rows if r['id']==id and r['mode']==mode})==1 for id in m['prompt_tokens']) for mode in m['modes']}
report={'rows':len(rows),'complete':True,'source_hashes_match':True,'parity_failures':len(failed),
        'failed_cases':failed,'stock_repeat_consistent':stock_repeat_consistent,'repeat_consistent_by_mode':repeat_consistent}
(a.directory/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
