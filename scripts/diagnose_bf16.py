"""Separate BF16 sampler effects from block-forward numerical effects.

Run on an Apple Silicon Mac with Metal. This uses the V1 diagnostic prompts,
including historically divergent cases, but produces a new isolated artifact.
It does not alter historical benchmark outputs or claim universal parity.
"""

import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generation_stream
from mlx_lm.models.cache import make_prompt_cache
from specdecode.engine import run, stock_greedy


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_mismatch(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None)


def serial_state(model, prompt, continuation, offset):
    """Recreate the stock prefill shape, then force its output one token at a time."""
    cache = make_prompt_cache(model)
    with mx.stream(generation_stream):
        for i in range(0, len(prompt) - 1, 512):
            part = prompt[i:min(i+512, len(prompt)-1)]
            model(mx.array(part)[None], cache=cache)
            mx.eval([c.state for c in cache])
        if offset:
            for token in [prompt[-1]] + continuation[:offset-1]:
                model(mx.array([[token]]), cache=cache)
                mx.eval([c.state for c in cache])
    mx.synchronize(generation_stream)
    return cache


def compare_shapes(model, cache, tokens, offset):
    block_cache, step_cache = copy.deepcopy(cache), copy.deepcopy(cache)
    with mx.stream(generation_stream):
        block = model(mx.array(tokens)[None], cache=block_cache)[0]
        serial = mx.concatenate(
            [model(mx.array([[token]]), cache=step_cache)[0, -1:, :] for token in tokens],
            axis=0,
        )
        mx.eval(block, serial)
        direct_block = mx.argmax(block, axis=-1).tolist()
        direct_serial = mx.argmax(serial, axis=-1).tolist()
        normalized_block = stock_greedy(block).tolist()
        normalized_serial = stock_greedy(serial).tolist()
        max_abs = float(mx.max(mx.abs(block.astype(mx.float32) - serial.astype(mx.float32))).item())
    mx.synchronize(generation_stream)
    return {
        "offset": offset, "width": len(tokens) - 1,
        "max_absolute_logit_difference": max_abs,
        "normalization_changes_block_argmax": [offset+i for i, (a, b) in enumerate(zip(direct_block, normalized_block)) if a != b],
        "normalization_changes_serial_argmax": [offset+i for i, (a, b) in enumerate(zip(direct_serial, normalized_serial)) if a != b],
        "block_vs_serial_direct": [offset+i for i, (a, b) in enumerate(zip(direct_block, direct_serial)) if a != b],
        "block_vs_serial_stock_normalized": [offset+i for i, (a, b) in enumerate(zip(normalized_block, normalized_serial)) if a != b],
        "first_block_prediction": normalized_block[0],
        "first_serial_prediction": normalized_serial[0],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ids", nargs="+", default=("open_0", "open_1", "reason_1"))
    p.add_argument("--offsets", type=int, nargs="+", default=(0, 16, 32, 48, 64))
    p.add_argument("--max-tokens", type=int, default=96)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output directory; diagnostic runs are immutable")
    if args.max_tokens < 10 or any(i < 0 for i in args.offsets):
        p.error("Use at least 10 output tokens and nonnegative offsets")
    suite_path = ROOT / "benchmarks/prompts.jsonl"
    suite = {r["id"]: r for r in (json.loads(s) for s in suite_path.read_text().splitlines())}
    if any(i not in suite for i in args.ids):
        p.error("Unknown prompt ID in --ids")
    lock = json.loads((ROOT / "model.lock.json").read_text())
    for name, digest in lock["files_sha256"].items():
        if sha(ROOT / "models/target" / name) != digest:
            raise RuntimeError(f"Model file hash mismatch: {name}")
    model, tok = load(str(ROOT / "models/target"))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    args.output.mkdir(parents=True)
    meta = {
        "command": sys.argv, "dtype": "bfloat16", "model_lock_sha256": sha(ROOT / "model.lock.json"),
        "suite_sha256": sha(suite_path), "engine_sha256": sha(ROOT / "specdecode/engine.py"),
        "script_sha256": sha(__file__), "mlx_version": importlib.metadata.version("mlx"),
        "mlx_lm_version": importlib.metadata.version("mlx-lm"), "device": mx.device_info(),
        "scope": "Teacher-forced shape comparison from equal serial caches, plus measured full outputs; diagnostic only",
    }
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    results = []
    for ident in args.ids:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": suite[ident]["prompt"]}],
            tokenize=True, add_generation_prompt=True,
        )
        eos = set(tok.eos_token_ids)
        full = {mode: run(model, prompt, eos, args.max_tokens, mode)["tokens"]
                for mode in ("stock", "plain", "fixed8")}
        continuation = full["stock"]
        comparisons = []
        for offset in args.offsets:
            if offset + 8 >= len(continuation):
                continue
            cache = serial_state(model, prompt, continuation, offset)
            pending = prompt[-1] if offset == 0 else continuation[offset-1]
            for width in (1, 2, 4, 8):
                entry = compare_shapes(model, cache, [pending] + continuation[offset:offset+width], offset)
                entry["stock_token_at_offset"] = continuation[offset]
                comparisons.append(entry)
            del cache
            mx.clear_cache()
        result = {
            "id": ident, "stock_length": len(continuation),
            "plain_first_mismatch": first_mismatch(full["plain"], continuation),
            "fixed8_first_mismatch": first_mismatch(full["fixed8"], continuation),
            "shape_comparisons": comparisons,
        }
        results.append(result)
        print(f"{ident}: plain mismatch={result['plain_first_mismatch']}, fixed8 mismatch={result['fixed8_first_mismatch']}", flush=True)
    (args.output / "diagnostic.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote BF16 diagnostic to {args.output}")


if __name__ == "__main__":
    main()
