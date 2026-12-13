"""Randomized, paired, warm single-request benchmark with exact token checks."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mlx.core as mx
from mlx_lm import load
from specdecode.engine import run
from specdecode.telemetry import snapshot


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path('results/main'))
    p.add_argument('--suite', type=Path, default=Path('benchmarks/prompts.jsonl'))
    p.add_argument('--split', choices=['calibration','evaluation','all'], default='evaluation')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--modes', nargs='+', default=['stock','plain','fixed2','fixed4','fixed8','adaptive'])
    p.add_argument('--seed', type=int, default=20261205)
    p.add_argument('--dtype', choices=['native','float32'], default='native')
    p.add_argument('--balanced', action='store_true',
                   help='Rotate a randomized per-prompt order over repeats and record host state')
    args = p.parse_args()
    if len(set(args.modes)) != len(args.modes):
        p.error('modes must be unique')
    if args.dtype != 'native' and any(m.startswith('fixed8_wavefront') for m in args.modes):
        p.error('fixed8_wavefront requires native BF16')
    if args.repeats < 1 or args.max_tokens < 1:
        p.error('repeats and max-tokens must be positive')
    if 'stock' not in args.modes:
        p.error('stock baseline is required')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'raw.jsonl').exists():
        p.error('output already contains a run; use a new directory')
    lock = json.loads((ROOT/'model.lock.json').read_text())
    for name, expected in lock['files_sha256'].items():
        with (ROOT/'models/target'/name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise RuntimeError(f'Model file hash mismatch: {name}')
    model, tokenizer = load(str(ROOT/'models/target'))
    if args.dtype == 'float32':
        model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    rows = [json.loads(line) for line in args.suite.read_text().splitlines()]
    rows = [r for r in rows if args.split == 'all' or r['split'] == args.split]
    if not rows:
        p.error('empty split')
    if len({r['id'] for r in rows}) != len(rows):
        p.error('duplicate prompt IDs')
    prompts = {r['id']: tokenizer.apply_chat_template([{'role':'user','content':r['prompt']}], tokenize=True, add_generation_prompt=True) for r in rows}
    eos = set(tokenizer.eos_token_ids)
    source_files = sorted(list((ROOT/'specdecode').glob('*.py')) + list((ROOT/'scripts').glob('*.py')))
    metadata = {'command':sys.argv, 'python':sys.version, 'platform':platform.platform(),
                'device':mx.device_info(), 'packages':{n:importlib.metadata.version(n) for n in ('mlx','mlx-metal','mlx-lm','numpy','transformers','huggingface-hub')},
                'model':json.loads((ROOT/'model.lock.json').read_text()),
                'suite_sha256':sha(args.suite), 'sources_sha256':{str(f.relative_to(ROOT)):sha(f) for f in source_files},
                'seed':args.seed, 'max_tokens':args.max_tokens, 'repeats':args.repeats, 'modes':args.modes,
                'eos_ids':sorted(eos), 'prompt_tokens':prompts,
                'clock':'perf_counter; default and generation streams synchronized at boundaries',
                'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                'thermal_control':'No enforced thermal isolation; randomized paired order; warm runs',
                'dtype':args.dtype, 'sampling':'greedy; batch=1; original weight values; no prefix reuse'}
    metadata['balanced'] = args.balanced
    if args.balanced:
        metadata['thermal_control'] = 'Rotating paired order with host snapshots. No timing exclusions.'
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    for source in source_files + [ROOT/'requirements.lock', ROOT/'model.lock.json', args.suite.resolve()]:
        dest = args.output/'source'/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    # Warm each mode with an independent, repetitive prompt; discard timings.
    warm = tokenizer.apply_chat_template([{'role':'user','content':'Repeat exactly: '+ 'A red fox walks beside the quiet river. '*12}], tokenize=True, add_generation_prompt=True)
    for mode in args.modes:
        run(model,warm,eos,32,mode)
    rng = random.Random(args.seed)
    jobs = [(rep,row) for rep in range(args.repeats) for row in rows]
    rng.shuffle(jobs)
    orders = {}
    if args.balanced:
        for row in rows:
            orders[row['id']] = rng.sample(args.modes, len(args.modes))
    failures = 0
    with (args.output/'raw.jsonl').open('w', buffering=1) as f:
        for rep,row in jobs:
            if args.balanced:
                base = orders[row['id']]
                pos = rep % len(base)
                modes = base[pos:] + base[:pos]
            else:
                modes = args.modes.copy()
                rng.shuffle(modes)
            batch = {}
            for order,mode in enumerate(modes):
                if args.balanced:
                    before = snapshot()
                mx.clear_cache()
                r = run(model,prompts[row['id']],eos,args.max_tokens,mode)
                if args.balanced:
                    r.update(host_before=before, host_after=snapshot())
                r.update(id=row['id'], category=row['category'], repeat=rep, mode=mode, order=order, prompt_length=len(prompts[row['id']]))
                r['text'] = tokenizer.decode(r['tokens'])
                batch[mode] = r
                print(f"{row['id']} rep={rep} {mode}: {r['tokens_per_second']:.2f} tok/s ({len(r['tokens'])} tokens)",flush=True)
            expected = batch['stock']['tokens']
            for mode,r in batch.items():
                r['token_parity'] = r['tokens'] == expected
                r['first_mismatch'] = next((i for i,(a,b) in enumerate(zip(r['tokens'],expected)) if a!=b), min(len(r['tokens']),len(expected)) if len(r['tokens'])!=len(expected) else None)
                failures += not r['token_parity']
                f.write(json.dumps(r)+'\n')
    print(f'Completed; parity failures={failures}',flush=True)
    if failures:
        raise SystemExit(2)

if __name__ == '__main__':
    main()
