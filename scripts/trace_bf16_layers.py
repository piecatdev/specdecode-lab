"""Locate the first Qwen2 layer with BF16 block/serial divergence.

This diagnostic is specific to the pinned Qwen2 model. It validates that the
instrumented forward returns the same logits as the normal model forward at
each shape before attributing any difference to a layer.
"""

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generation_stream
from mlx_lm.models.base import create_attention_mask
from specdecode.engine import run
from specdecode.cases import select_shadow_case
from specdecode.numerical import stock_greedy
from scripts.diagnose_bf16 import serial_state, sha


def forward_with_layers(model, tokens, cache):
    inner = model.model
    x = mx.array(tokens)[None]
    h = inner.embed_tokens(x)
    mask = create_attention_mask(h, cache[0])
    layers = []
    for layer, layer_cache in zip(inner.pipeline_layers, cache, strict=True):
        h = layer(h, mask, layer_cache)
        layers.append(h)
    h = inner.norm(h)
    logits = inner.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h)
    mx.eval(logits, *layers)
    return logits[0], [state[0] for state in layers]


def maximum_delta(a, b):
    if a.shape != b.shape:
        raise ValueError(f"Different array shapes: {a.shape} vs {b.shape}")
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def normal_forward(model, cache, tokens):
    logits = model(mx.array(tokens)[None], cache=cache)[0]
    mx.eval(logits)
    return logits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, help="Shadow benchmark directory; replay its first live divergence")
    p.add_argument("--kind", choices=("either", "decision", "cache"), default="either")
    p.add_argument("--id", default="open_1")
    p.add_argument("--offset", type=int, default=32)
    p.add_argument("--width", type=int, choices=(1, 2, 4, 8), default=8)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or a.offset < 0:
        p.error("Use a new output file and a nonnegative offset")
    lock = json.loads((ROOT / "model.lock.json").read_text())
    for name, digest in lock["files_sha256"].items():
        if sha(ROOT / "models/target" / name) != digest:
            raise RuntimeError(f"Model file hash mismatch: {name}")
    model, tok = load(str(ROOT / "models/target"))
    if model.model.__class__.__name__ != "Qwen2Model" or model.model.pipeline_size != 1:
        p.error("This layer tracer supports only the unsharded pinned Qwen2 model")
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    suite_path = ROOT / "benchmarks/prompts.jsonl"
    case = None
    if a.run:
        metadata = json.loads((a.run / "metadata.json").read_text())
        if metadata["model"] != lock or metadata["dtype"] != "native":
            p.error("Shadow run must use the pinned native-BF16 model")
        if metadata["suite_sha256"] != sha(suite_path):
            p.error("Shadow run suite differs from the current suite")
        for source in sorted((ROOT / "specdecode").glob("*.py")):
            name = str(source.relative_to(ROOT))
            if metadata["sources_sha256"].get(name) != sha(source):
                p.error(f"Shadow run source differs from the current source: {name}")
        rows = [json.loads(line) for line in (a.run / "raw.jsonl").read_text().splitlines()]
        case = select_shadow_case(rows, metadata, a.kind)
        prompt, continuation = case["prompt"], case["continuation"]
        offset, inputs = case["offset"], [case["pending"]] + case["draft"]
    else:
        suite = {r["id"]: r for r in (json.loads(s) for s in suite_path.read_text().splitlines())}
        if a.id not in suite:
            p.error("Unknown prompt ID")
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": suite[a.id]["prompt"]}],
            tokenize=True, add_generation_prompt=True,
        )
        continuation = run(model, prompt, set(tok.eos_token_ids), max(96, a.offset+a.width+2), "stock")["tokens"]
        if a.offset + a.width >= len(continuation):
            p.error("Stock stopped before the selected offset and width")
        offset = a.offset
        pending = prompt[-1] if offset == 0 else continuation[offset-1]
        inputs = [pending] + continuation[offset:offset+a.width]
    base = serial_state(model, prompt, continuation, offset)
    block_cache, serial_cache = copy.deepcopy(base), copy.deepcopy(base)
    check_block_cache, check_serial_cache = copy.deepcopy(base), copy.deepcopy(base)
    with mx.stream(generation_stream):
        block_logits, block_layers = forward_with_layers(model, inputs, block_cache)
        serial_logits, serial_layers = [], [[] for _ in block_layers]
        for token in inputs:
            logits, states = forward_with_layers(model, [token], serial_cache)
            serial_logits.append(logits[-1])
            for record, state in zip(serial_layers, states, strict=True):
                record.append(state[-1])
        serial_logits = mx.stack(serial_logits)
        serial_layers = [mx.stack(states) for states in serial_layers]
        mx.eval(serial_logits, *serial_layers)
        check_block_logits = normal_forward(model, check_block_cache, inputs)
        check_serial_logits = mx.stack([normal_forward(model, check_serial_cache, [t])[-1] for t in inputs])
        mx.eval(check_serial_logits)
    mx.synchronize(generation_stream)
    instrumented_block_delta = maximum_delta(block_logits, check_block_logits)
    instrumented_serial_delta = maximum_delta(serial_logits, check_serial_logits)
    if instrumented_block_delta or instrumented_serial_delta:
        raise RuntimeError(
            f"Instrumentation changed logits (block={instrumented_block_delta}, "
            f"serial={instrumented_serial_delta}); layer attribution is invalid"
        )
    block_predictions = stock_greedy(block_logits).tolist()
    serial_predictions = stock_greedy(serial_logits).tolist()
    layer_rows = []
    for i, (block_h, serial_h, block_kv, serial_kv) in enumerate(
        zip(block_layers, serial_layers, block_cache, serial_cache, strict=True)
    ):
        hidden_delta = maximum_delta(block_h, serial_h)
        kv_delta = max(
            maximum_delta(
                getattr(block_kv, name)[..., base[i].offset:block_kv.offset, :],
                getattr(serial_kv, name)[..., base[i].offset:serial_kv.offset, :],
            ) for name in ("keys", "values")
        )
        layer_rows.append({"layer": i, "hidden_max_abs": hidden_delta, "new_kv_max_abs": kv_delta})
    result = {
        "id": case["id"] if case else a.id, "offset": offset, "width": len(inputs)-1,
        "source": "live shadow round" if case else "stock teacher-forced continuation",
        "case": {key: value for key, value in case.items() if key not in ("prompt", "continuation")} if case else None,
        "inputs": inputs, "block_predictions": block_predictions,
        "serial_predictions": serial_predictions,
        "first_decision_difference": next((i for i, (x, y) in enumerate(zip(block_predictions, serial_predictions)) if x != y), None),
        "suite_sha256": sha(suite_path), "engine_sha256": sha(ROOT / "specdecode/engine.py"),
        "script_sha256": sha(__file__), "model_lock_sha256": sha(ROOT / "model.lock.json"),
        "instrumentation_block_logit_delta": instrumented_block_delta,
        "instrumentation_serial_logit_delta": instrumented_serial_delta,
        "block_serial_logit_max_abs": maximum_delta(block_logits, serial_logits),
        "first_hidden_difference_layer": next((r["layer"] for r in layer_rows if r["hidden_max_abs"]), None),
        "first_kv_difference_layer": next((r["layer"] for r in layer_rows if r["new_kv_max_abs"]), None),
        "layers": layer_rows,
        "scope": "Equal serial starting caches; Qwen2 layer audit. Replay proposes the exact live draft, including rejected tokens.",
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"First hidden layer difference: {result['first_hidden_difference_layer']}; "
          f"first K/V layer difference: {result['first_kv_difference_layer']}")


if __name__ == "__main__":
    main()
