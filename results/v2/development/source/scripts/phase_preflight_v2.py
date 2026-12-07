"""Validate requested phase switches on development records only."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mlx.core as mx
from mlx_lm import load
from specdecode.engine import run
from specdecode.phase_checks import check_phases
from specdecode.telemetry import wait_ready

wait_ready();model,tok=load(str(ROOT/'models/target'));model.set_dtype(mx.float32);mx.eval(model.parameters())
suite=ROOT/'benchmarks/v2/prompts.jsonl';results=[]
for row in map(json.loads,suite.read_text().splitlines()):
    if row['split']!='development' or not row['category'].startswith('phase_'):continue
    prompt=tok.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=True,add_generation_prompt=True)
    r=run(model,prompt,set(tok.eos_token_ids),512,'stock');r['text']=tok.decode(r['tokens'])
    r.update(id=row['id'],checks=check_phases(r['text'],row['prompt'],row['category']))
    results.append(r);print(row['id'],r['checks'],flush=True)
path=ROOT/'results/v2/phase-preflight.json'
path.write_text(json.dumps({'suite_sha256':hashlib.sha256(suite.read_bytes()).hexdigest(),'purpose':'Development-only instruction compliance, not performance or selection evidence','rows':results},indent=2)+'\n')
if not all(r['checks']['phase_contract_pass'] for r in results):raise SystemExit(2)
