"""Frozen-protocol paired benchmark with host gates and drift sentinels."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import mlx.core as mx
from mlx_lm import load
from specdecode.engine import run
from specdecode.telemetry import snapshot,wait_ready,eligible,command


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def encode(tok,prompt):
    return tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['development','evaluation'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--selection',type=Path,default=Path('benchmarks/v2/selection.lock.json'))
    a=p.parse_args()
    protocol=json.loads((ROOT/'benchmarks/v2/protocol.json').read_text())
    if (a.output/'raw.jsonl').exists():p.error('Use a new output directory; raw data cannot be overwritten')
    suite_path=ROOT/'benchmarks/v2/prompts.jsonl'
    manifest=json.loads((ROOT/'benchmarks/v2/manifest.json').read_text())
    assert sha(suite_path)==manifest['suite_sha256']
    suite=[json.loads(s) for s in suite_path.read_text().splitlines()]
    rows=[r for r in suite if r['split']==a.split]
    files=sorted(list((ROOT/'specdecode').glob('*.py'))+list((ROOT/'scripts').glob('*.py'))+list((ROOT/'tests').glob('*.py')))
    if a.split=='development':
        modes=protocol['development_modes'];repeats=protocol['development_repeats']
        selection=None
    else:
        selection=json.loads(a.selection.read_text())
        assert selection['protocol_sha256']==sha(ROOT/'benchmarks/v2/protocol.json')
        assert selection['suite_sha256']==sha(suite_path)
        for name,value in selection['frozen_sources'].items():assert sha(ROOT/name)==value,name
        modes=['stock',selection['fixed_mode'],selection['adaptive_mode'],'heuristic']
        repeats=protocol['evaluation_repeats']
    a.output.mkdir(parents=True,exist_ok=True)
    initial=wait_ready()
    model_lock=json.loads((ROOT/'model.lock.json').read_text())
    for name,value in model_lock['files_sha256'].items():
        with (ROOT/'models/target'/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==value
    model,tok=load(str(ROOT/'models/target'));model.set_dtype(mx.float32);mx.eval(model.parameters())
    eos=set(tok.eos_token_ids);prompts={r['id']:encode(tok,r['prompt']) for r in rows}
    sentinel_prompt=encode(tok,'Explain why measuring latency and throughput separately is important for computer systems.')
    metadata={'command':sys.argv,'protocol':protocol,'protocol_sha256':sha(ROOT/'benchmarks/v2/protocol.json'),
              'suite_sha256':sha(suite_path),'model':model_lock,'selection':selection,'split':a.split,
              'repeats':repeats,'modes':modes,'max_tokens':512,'limits':{r['id']:r['max_tokens'] for r in rows},
              'prompt_tokens':prompts,'eos_ids':sorted(eos),'seed':protocol['seed'],'dtype':'float32',
              'device':mx.device_info(),'python':sys.version,'platform':platform.platform(),
              'packages':{n:importlib.metadata.version(n) for n in ('mlx','mlx-metal','mlx-lm','numpy','transformers','huggingface-hub')},
              'sources_sha256':{str(f.relative_to(ROOT)):sha(f) for f in files},
              'host_initial':initial,'power_settings':command(['pmset','-g','custom']),
              'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              'clock':'perf_counter; default and generation streams synchronized; telemetry and cooldown outside timing'}
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    extras=[ROOT/'requirements.lock',ROOT/'model.lock.json',*list((ROOT/'benchmarks/v2').glob('*'))]
    for source in files+[f for f in extras if f.is_file()]:
        dest=a.output/'source'/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    warm=encode(tok,'Repeat exactly: '+'A red fox walks beside the quiet river. '*20)
    for mode in modes:run(model,warm,eos,64,mode)
    run(model,sentinel_prompt,eos,32,'stock')
    rng=random.Random(protocol['seed'])
    orders={}
    for row in rows:
        order=modes.copy();rng.shuffle(order);orders[row['id']]=order
    jobs=[(rep,row) for rep in range(repeats) for row in rows];rng.shuffle(jobs)
    warmed=set();failures=0
    with (a.output/'raw.jsonl').open('w',buffering=1) as f, (a.output/'blocks.jsonl').open('w',buffering=1) as blocks:
        for block_index,(rep,row) in enumerate(jobs):
            base_order=orders[row['id']];shift=rep%len(modes)
            order=base_order[shift:]+base_order[:shift]
            # Shape/prompt warmup is completed before the sentinel bracket.
            for mode in order:
                if (row['id'],mode) not in warmed:
                    run(model,prompts[row['id']],eos,16,mode);warmed.add((row['id'],mode))
            readiness=wait_ready()
            mx.clear_cache();before=run(model,sentinel_prompt,eos,32,'stock')
            batch={}
            for pos,mode in enumerate(order):
                time.sleep(protocol['cooldown_seconds'])
                gates=wait_ready();pre=gates[-1]
                mx.clear_cache()
                r=run(model,prompts[row['id']],eos,row['max_tokens'],mode)
                post=snapshot()
                r.update(id=row['id'],category=row['category'],source_id=row['source_id'],repeat=rep,mode=mode,order=pos,block=block_index,
                         prompt_length=len(prompts[row['id']]),max_tokens=row['max_tokens'],host_before=pre,host_after=post,
                         host_eligible=eligible(pre) and eligible(post),host_wait_observations=gates)
                r['text']=tok.decode(r['tokens']);batch[mode]=r
                print(f"{a.split} block={block_index+1}/{len(jobs)} {row['id']} rep={rep} {mode}: {r['tokens_per_second']:.2f} tok/s ({len(r['tokens'])} tokens)",flush=True)
            mx.clear_cache();after=run(model,sentinel_prompt,eos,32,'stock')
            drift=max(before['seconds']/after['seconds'],after['seconds']/before['seconds'])-1
            clean=(drift<=protocol['sentinel_drift_limit'] and before['tokens']==after['tokens'] and all(r['host_eligible'] for r in batch.values()))
            blocks.write(json.dumps({'block':block_index,'id':row['id'],'repeat':rep,'readiness':readiness,'sentinel_before':before,'sentinel_after':after,'drift_fraction':drift,'clean':clean})+'\n')
            reference=batch['stock']['tokens']
            for r in batch.values():
                r['token_parity']=r['tokens']==reference
                r['first_mismatch']=next((i for i,(x,y) in enumerate(zip(r['tokens'],reference)) if x!=y),min(len(r['tokens']),len(reference)) if len(r['tokens'])!=len(reference) else None)
                r['clean_block']=clean;r['sentinel_drift_fraction']=drift
                failures+=not r['token_parity'];f.write(json.dumps(r)+'\n')
    (a.output/'completed.json').write_text(json.dumps({'rows':len(jobs)*len(modes),'parity_failures':failures,'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2)+'\n')
    print(f'Completed {a.split}; parity failures={failures}',flush=True)
    if failures:raise SystemExit(2)

if __name__=='__main__':main()
