"""Paired, teacher-forced GPU cost profile for 0/1/2/4/8 proposals.

Run on Apple Silicon with Metal, one GPU process at a time. Width zero is an
ordinary one-token target step. At a fixed prefix, all widths receive a clone
of the same KV cache. The proposed continuation comes from stock output so
the experiment isolates verifier *shape cost*, not lookup quality. Acceptance
must be read separately from analyze_verification.py; never infer it here.
"""

import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generation_stream
from mlx_lm.models.cache import make_prompt_cache
from specdecode.engine import run, stock_greedy
from specdecode.telemetry import snapshot

WIDTHS = (0, 1, 2, 4, 8)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prefix_cache(model, tokens):
    cache = make_prompt_cache(model)
    with mx.stream(generation_stream):
        for i in range(0, len(tokens), 512):
            model(mx.array(tokens[i:i+512])[None], cache=cache)
            mx.eval([c.state for c in cache])
    mx.synchronize(generation_stream)
    return cache


def verify_once(model, base_cache, pending, proposals):
    cache = copy.deepcopy(base_cache)
    mx.eval([c.state for c in cache])
    mx.synchronize(generation_stream)
    mx.synchronize()
    start = time.perf_counter()
    with mx.stream(generation_stream):
        predictions = stock_greedy(model(mx.array([pending] + proposals)[None], cache=cache)[0]).tolist()
    mx.synchronize(generation_stream)
    mx.synchronize()
    elapsed = time.perf_counter() - start
    del cache
    return elapsed, predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--offsets", type=int, nargs="+", default=(8, 48, 96))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.repeats < 1 or args.max_tokens < 10 or any(i < 0 for i in args.offsets):
        p.error("Use positive repeats, at least 10 output tokens, and nonnegative offsets")
    if args.output.exists():
        p.error("Use a new output directory; profiles are immutable")
    suite_path = ROOT / "benchmarks/v2/prompts.jsonl"
    suite = [json.loads(s) for s in suite_path.read_text().splitlines()]
    # One held-out example from each category; no policy tuning on these rows.
    prompts = {}
    for row in suite:
        if row["split"] == "evaluation" and row["category"] not in prompts:
            prompts[row["category"]] = row
    lock = json.loads((ROOT / "model.lock.json").read_text())
    for name, digest in lock["files_sha256"].items():
        if sha(ROOT / "models/target" / name) != digest:
            raise RuntimeError(f"Model file hash mismatch: {name}")
    model, tok = load(str(ROOT / "models/target"))
    model.set_dtype(getattr(mx, args.dtype))
    mx.eval(model.parameters())
    eos = set(tok.eos_token_ids)
    args.output.mkdir(parents=True)
    metadata = {
        "command": sys.argv, "dtype": args.dtype, "widths": WIDTHS,
        "target_input_positions": [w + 1 for w in WIDTHS],
        "repeats": args.repeats, "requested_offsets": args.offsets, "seed": args.seed,
        "suite_sha256": sha(suite_path), "model_lock_sha256": sha(ROOT / "model.lock.json"),
        "engine_sha256": sha(ROOT / "specdecode/engine.py"), "script_sha256": sha(__file__),
        "mlx_version": importlib.metadata.version("mlx"),
        "mlx_lm_version": importlib.metadata.version("mlx-lm"),
        "python": sys.version, "platform": platform.platform(), "device": mx.device_info(),
        "host_before": snapshot(),
        "timing": "Cache cloning/prefill excluded; stock-normalized greedy and both stream syncs included",
        "interpretation": "Teacher-forced continuation isolates shape cost; acceptance is not estimated",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rng = random.Random(args.seed)
    with (args.output / "raw.jsonl").open("w", buffering=1) as output:
        for category, row in prompts.items():
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=True, add_generation_prompt=True,
            )
            continuation = run(model, prompt, eos, args.max_tokens, "stock")["tokens"]
            for offset in args.offsets:
                if offset + max(WIDTHS) >= len(continuation):
                    continue
                prefix = prompt[:-1] if offset == 0 else prompt + continuation[:offset-1]
                pending = prompt[-1] if offset == 0 else continuation[offset-1]
                base_cache = prefix_cache(model, prefix)
                # Discard one run per shape at this exact prefix.
                for width in WIDTHS:
                    verify_once(model, base_cache, pending, continuation[offset:offset+width])
                for rep in range(args.repeats):
                    order = list(WIDTHS)
                    rng.shuffle(order)
                    for width in order:
                        proposals = continuation[offset:offset+width]
                        seconds, predictions = verify_once(model, base_cache, pending, proposals)
                        output.write(json.dumps({
                            "id": row["id"], "category": category, "offset": offset,
                            "repeat": rep, "width": width, "target_positions": width + 1,
                            "seconds": seconds, "first_prediction_matches_stock": predictions[0] == continuation[offset],
                            "block_predictions_match_stock": predictions == continuation[offset:offset+width+1],
                        }) + "\n")
                del base_cache
                mx.clear_cache()
            print(f"profiled {row['id']} ({category})", flush=True)
    metadata["host_after"] = snapshot()
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote paired width costs to {args.output}")


if __name__ == "__main__":
    main()
