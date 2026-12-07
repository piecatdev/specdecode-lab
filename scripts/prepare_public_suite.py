"""Pin public data, select disjoint source IDs, and build workload adaptations.

This is not an official Dolly/HumanEval accuracy benchmark. Dataset code is never
executed. Source texts retain upstream licenses; see benchmarks/v2/NOTICE.md.
"""
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'benchmarks/v2'
CACHE=ROOT/'.cache/public-data'
SEED='specdecode-public-v2-20261206'

def fetch(url):
    req=urllib.request.Request(url,headers={'User-Agent':'specdecode-lab/0.2'})
    with urllib.request.urlopen(req,timeout=60) as f:return f.read()

def digest(b):return hashlib.sha256(b).hexdigest()

def main():
    DEST.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    lockfile=DEST/'sources.lock.json'
    if lockfile.exists():
        lock=json.loads(lockfile.read_text())
    else:
        hf=json.loads(fetch('https://huggingface.co/api/datasets/databricks/databricks-dolly-15k'))['sha']
        gh=json.loads(fetch('https://api.github.com/repos/openai/human-eval/commits/master'))['sha']
        lock={'dolly':{'revision':hf,'url':f'https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/{hf}/databricks-dolly-15k.jsonl','license':'CC-BY-SA-3.0'},'humaneval':{'revision':gh,'url':f'https://raw.githubusercontent.com/openai/human-eval/{gh}/data/HumanEval.jsonl.gz','license':'MIT'}}
    data={}
    for key,source in lock.items():
        path=CACHE/key
        b=path.read_bytes() if path.exists() else fetch(source['url'])
        if 'sha256' in source:assert digest(b)==source['sha256'],key
        source['sha256']=digest(b);path.write_bytes(b)
        text=gzip.decompress(b).decode() if key=='humaneval' else b.decode()
        data[key]=[json.loads(s) for s in text.splitlines() if s.strip()]
    lockfile.write_text(json.dumps(lock,indent=2)+'\n')
    groups={c:[] for c in ('extraction','summarization','open','code_edit','phase_copy_first','phase_open_first')}
    for i,r in enumerate(data['dolly']):
        c={'information_extraction':'extraction','summarization':'summarization','creative_writing':'open'}.get(r['category'])
        if c is None:continue
        context=r['context'].strip();instruction=r['instruction'].strip()
        if c!='open' and not 100<=len(context.split())<=350:continue
        if c=='open' and (context or not 8<=len(instruction.split())<=90):continue
        source_id=f'dolly/{i}'
        prompt=instruction+ ('\n\n'+context if context else '')
        groups[c].append({'source_id':source_id,'source':'dolly','source_category':r['category'],'prompt':prompt,'context':context})
    for r in data['humaneval']:
        code=r['prompt']+r['canonical_solution']
        if not 60<=len(code.split())<=250:continue
        groups['code_edit'].append({'source_id':r['task_id'],'source':'humaneval','source_category':'canonical_solution_edit','prompt':f'Rename the Python function `{r["entry_point"]}` to `updated_{r["entry_point"]}`. Update its references consistently. Return the complete revised code, including its docstring, and nothing else.\n\n```python\n{code}\n```'})
    # Phase stress inputs use separate public passages; labels are never passed
    # to the controller. Markers allow a post-hoc check that the model switched.
    phases=[]
    for i,r in enumerate(data['dolly']):
        context=r['context'].strip()
        if r['category']!='closed_qa' or not 70<=len(context.split())<=110:continue
        phases.append({'source_id':f'dolly/{i}','source':'dolly','source_category':'closed_qa_phase_adaptation','context':context})
    used=set();rows=[]
    for category,pool in groups.items():
        pool=phases if category.startswith('phase_') else pool
        pool=sorted(pool,key=lambda r:digest((SEED+category+r['source_id']).encode()))
        chosen=[]
        for r in pool:
            # Exclude duplicate contexts, not just duplicate row IDs.
            key=digest(r.get('context',r['prompt'] if 'prompt' in r else '').encode()) if r.get('context') else digest(r['prompt'].encode())
            if r['source_id'] in used or key in used:continue
            used.update([r['source_id'],key]);chosen.append(r)
            if len(chosen)==3:break
        assert len(chosen)==3,category
        for i,r in enumerate(chosen):
            split='development' if i==0 else 'evaluation'
            if category.startswith('phase_'):
                steps=['Your response must begin with [COPY]. Copy every word of the passage below, without summarizing it. After copying the complete passage, write [ORIGINAL] and a separate explanation of about 100 words about how to plan a family picnic on a rainy day.', 'Your response must begin with [ORIGINAL]. Explain in about 100 words why the Moon has phases. After that explanation, write [COPY] and copy every word of the passage below, without summarizing it.']
                prompt=steps[category=='phase_open_first']+' Include both sections, without any other introduction.\n\nPassage:\n'+r['context']
            else:prompt=r['prompt']
            rows.append({'id':f'{category}_{split}_{i}','category':category,'split':split,'source':r['source'],'source_id':r['source_id'],'source_revision':lock[r['source']]['revision'],'source_category':r['source_category'],'max_tokens':512 if category.startswith('phase_') else 256,'prompt':prompt})
    suite=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    (DEST/'prompts.jsonl').write_text(suite)
    manifest={'selection_seed':SEED,'suite_sha256':digest(suite.encode()),'development':[r['id'] for r in rows if r['split']=='development'],'evaluation':[r['id'] for r in rows if r['split']=='evaluation'],'source_ids_disjoint':True,'phase_template_revision':'2.2: explicit section sequence and independent original task, revised using development-only pilot before evaluation', 'note':'One development and two evaluation records per category. Source-ID filtering fixed before any output; phase instructions revised on development-only preflight; evaluation outputs unobserved before freeze; no canonical code execution or reference-answer tuning.'}
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
