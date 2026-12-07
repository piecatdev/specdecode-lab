"""Compare block and serial forward passes from identical cache states.

Uses a fixed teacher-forced continuation, not a diverging autoregressive path.
This isolates numerical shape effects from acceptance and cache rollback.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from specdecode.engine import run

p=argparse.ArgumentParser()
p.add_argument('--output', type=Path, default=Path('results/numerics.json'))
a=p.parse_args()
model,tok=load('models/target')
row=next(json.loads(s) for s in open('benchmarks/prompts.jsonl') if json.loads(s)['id']=='calibration_open')
prompt=tok.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=True,add_generation_prompt=True)
results=[]
for dtype in ('bfloat16','float32'):
    model.set_dtype(getattr(mx,dtype)); mx.eval(model.parameters())
    continuation=run(model,prompt,set(tok.eos_token_ids),64,'stock')['tokens']
    for width in (2,4,8):
        cache=make_prompt_cache(model)
        model(mx.array(prompt)[None],cache=cache)
        mx.eval([c.state for c in cache])
        diffs=[]
        max_abs=0.0
        for offset in range(0,len(continuation)-width,width):
            tokens=continuation[offset:offset+width]
            parallel_cache=copy.deepcopy(cache)
            block=model(mx.array(tokens)[None],cache=parallel_cache)[0]
            serial=mx.concatenate([model(mx.array([[t]]),cache=cache)[0] for t in tokens],axis=0)
            b=mx.argmax(block,axis=-1).tolist(); s=mx.argmax(serial,axis=-1).tolist()
            max_abs=max(max_abs,float(mx.max(mx.abs(block-serial)).item()))
            diffs.extend({'position':offset+i,'block_token':bb,'serial_token':ss} for i,(bb,ss) in enumerate(zip(b,s)) if bb!=ss)
        results.append({'dtype':dtype,'block_width':width,'argmax_mismatches':diffs,'max_absolute_logit_difference':max_abs})
        print(json.dumps(results[-1]),flush=True)
a.output.write_text(json.dumps(results,indent=2)+'\n')
