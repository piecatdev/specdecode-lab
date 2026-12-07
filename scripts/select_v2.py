"""Choose fixed length and cost-policy settings from DEVELOPMENT data only."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('development',type=Path);p.add_argument('--output',type=Path,default=Path('benchmarks/v2/selection.lock.json'));a=p.parse_args()
    if a.output.exists():p.error('Selection is immutable; use a new version/protocol for a different selection')
    meta=json.loads((a.development/'metadata.json').read_text())
    assert meta['split']=='development','Never select using evaluation data'
    assert (a.development/'completed.json').exists(),'Development run incomplete'
    rows=[json.loads(s) for s in (a.development/'raw.jsonl').read_text().splitlines()]
    expected={(i,r,m) for i in meta['prompt_tokens'] for r in range(meta['repeats']) for m in meta['modes']}
    assert {(r['id'],r['repeat'],r['mode']) for r in rows}==expected and len(rows)==len(expected)
    scores={}
    for mode in meta['modes']:
        group=[r for r in rows if r['mode']==mode]
        scores[mode]={'sum_median_seconds':sum(st.median(r['seconds'] for r in group if r['id']==i) for i in meta['prompt_tokens']),
                      'parity':all(r['token_parity'] for r in group),'runs':len(group)}
    def select(names):
        passing=[n for n in names if scores[n]['parity']]
        return min(passing or names,key=lambda n:scores[n]['sum_median_seconds']),bool(passing)
    fixed,fixed_valid=select(['fixed2','fixed4','fixed8'])
    adaptive,adaptive_valid=select(['adaptive','conservative'])
    frozen={name:meta['sources_sha256'][name] for name in ['specdecode/engine.py','specdecode/policy.py','specdecode/telemetry.py','scripts/benchmark_v2.py']}
    for name,value in frozen.items():assert sha(ROOT/name)==value,'Source changed since development: '+name
    result={'development_path':str(a.development),'development_raw_sha256':sha(a.development/'raw.jsonl'),
            'protocol_sha256':meta['protocol_sha256'],'suite_sha256':meta['suite_sha256'],
            'fixed_mode':fixed,'adaptive_mode':adaptive,'fixed_development_parity_pass':fixed_valid,'adaptive_development_parity_pass':adaptive_valid,
            'frozen_sources':frozen,'scores':scores,'rule':meta['protocol']['selection_rule']}
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
