"""Compare precision experiments and the adaptive/fixed ablation from raw pairs."""
import argparse
import csv
import json
from pathlib import Path
import random
import statistics as st

p=argparse.ArgumentParser()
p.add_argument('--bf16',type=Path,default=Path('results/bf16'))
p.add_argument('--fp32',type=Path,default=Path('results/fp32'))
p.add_argument('--output',type=Path,default=Path('results/comparison.md'))
a=p.parse_args()
raw={label:[json.loads(s) for s in (d/'raw.jsonl').read_text().splitlines()] for label,d in [('BF16',a.bf16),('FP32',a.fp32)]}
meta={label:json.loads((d/'metadata.json').read_text()) for label,d in [('BF16',a.bf16),('FP32',a.fp32)]}
for key in ('max_tokens','repeats','prompt_tokens','modes','seed'):
    assert meta['BF16'][key]==meta['FP32'][key], f'Incomparable configurations: {key}'
assert meta['BF16']['model'] == meta['FP32']['model'], 'Different checkpoint files'
assert meta['BF16']['packages'] == meta['FP32']['packages'], 'Different runtime packages'
for name in ('specdecode/engine.py','specdecode/policy.py'):
    assert meta['BF16']['sources_sha256'][name] == meta['FP32']['sources_sha256'][name], f'Different engine: {name}'
for label,rows in raw.items():
    expected=len(meta[label]['prompt_tokens'])*meta[label]['repeats']*len(meta[label]['modes'])
    assert len(rows)==expected, f'Incomplete {label} run'
ids=sorted(meta['BF16']['prompt_tokens'])
index={label:{(r['id'],r['repeat'],r['mode']):r for r in rows} for label,rows in raw.items()}
def med(label,id,mode):
    return st.median(index[label][id,rep,mode]['seconds'] for rep in range(meta[label]['repeats']))
def speed(label,mode,group):
    return sum(med(label,i,'stock') for i in group)/sum(med(label,i,mode) for i in group)
lines=['# Final precision and policy comparison','','All times use explicit synchronization of both default and generation streams. Ten authored evaluation prompts, three repeats, 96-token cap. Token counts include EOS if emitted.',
       'Aggregate rates divide sums of per-prompt median output lengths by sums of median wall times. No model loading or tokenization is timed. Failed parity invalidates a behavior-preserving speedup claim.','',
       '| Mode | BF16 tokens/s | BF16 parity | FP32 tokens/s | FP32 parity |','|---|---:|---:|---:|---:|']
for mode in meta['BF16']['modes']:
    cells=[]
    for label in ('BF16','FP32'):
        rr=[r for r in raw[label] if r['mode']==mode]
        count=sum(st.median(len(index[label][i,rep,mode]['tokens']) for rep in range(meta[label]['repeats'])) for i in ids)
        tps=count/sum(med(label,i,mode) for i in ids)
        cells.extend([f'{tps:.2f}',f"{sum(r['token_parity'] for r in rr)}/{len(rr)}"])
    lines.append('| '+ ' | '.join([mode]+cells)+' |')
lines+=['','## Workload-specific speed ratios','','| Precision | Category | Adaptive / stock | Fixed-8 / stock | Adaptive parity | Fixed-8 parity |','|---|---|---:|---:|---:|---:|']
for label in ('BF16','FP32'):
    for cat in sorted({r['category'] for r in raw[label]}):
        group=sorted({r['id'] for r in raw[label] if r['category']==cat})
        rates=[]
        for mode in ('adaptive','fixed8'):
            rr=[r for r in raw[label] if r['category']==cat and r['mode']==mode]
            rates.append(f"{sum(r['token_parity'] for r in rr)}/{len(rr)}")
        lines.append(f"| {label} | {cat} | {speed(label,'adaptive',group):.3f}x | {speed(label,'fixed8',group):.3f}x | {rates[0]} | {rates[1]} |")
lines+=['','## Does the adaptive policy beat fixed-8?','',
        'Ratios below 1 mean adaptive is slower. These are exploratory timing comparisons when either method fails parity. Intervals use a paired hierarchical bootstrap: resample prompts, then paired repeat indices within each selected prompt (2,000 draws). Background load and thermals remain uncontrolled.','']
for label in ('BF16','FP32'):
    rng=random.Random(42)
    values=[]
    for _ in range(2000):
        numerator=denominator=0.0
        for i in rng.choices(ids,k=len(ids)):
            reps=rng.choices(range(meta[label]['repeats']),k=meta[label]['repeats'])
            numerator+=st.median(index[label][i,j,'fixed8']['seconds'] for j in reps)
            denominator+=st.median(index[label][i,j,'adaptive']['seconds'] for j in reps)
        values.append(numerator/denominator)
    values.sort()
    ratio=sum(med(label,i,'fixed8') for i in ids)/sum(med(label,i,'adaptive') for i in ids)
    lines.append(f'- {label}: adaptive throughput relative to fixed-8 = **{ratio:.3f}x**, paired hierarchical 95% interval [{values[49]:.3f}, {values[1949]:.3f}].')
lines+=['','## Cross-precision caveat','']
for mode in ('stock','adaptive','fixed8'):
    mismatch=sum(index['BF16'][i,j,'stock']['tokens']!=index['FP32'][i,j,mode]['tokens'] for i in ids for j in range(meta['BF16']['repeats']))
    lines.append(f'- FP32 `{mode}` differs from BF16 stock in {mismatch}/{len(ids)*meta["BF16"]["repeats"]} paired output sequences.')
lines+=['','FP32 exactly widens the original weight values but changes arithmetic and generally changes outputs relative to BF16. Precision runs are sequential, not interleaved, so cross-precision absolute timings are descriptive and may also reflect machine-state drift. Its speed ratios establish only a same-precision comparison; do not present them as exact preservation of native BF16 behavior.','',
        'See [BF16 details](bf16/summary.md), [FP32 details](fp32/summary.md), and the independent audit in each directory. Full numeric traces and source snapshots are retained. The [superseded experiments](exploratory/README.md) are excluded.']
a.output.write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
