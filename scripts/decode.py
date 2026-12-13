"""Generate one response with the local target and optionally verify its token IDs."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="User message. With no argument, read standard input.")
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--dtype", choices=("native", "float32"), default="native")
    parser.add_argument("--mode", choices=("reuse_tiled", "fixed8_tiled", "stock"), default="reuse_tiled")
    parser.add_argument("--check", action="store_true", help="Also generate with stock and compare token IDs")
    args = parser.parse_args()
    prompt = args.prompt if args.prompt is not None else sys.stdin.read()
    if not prompt.strip() or args.max_tokens < 1:
        parser.error("Provide a nonempty prompt and a positive token limit")
    if args.check and args.mode == "stock":
        parser.error("--check requires a candidate mode")
    path = ROOT / "models/target"
    if not (path / "model.safetensors").is_file():
        parser.error("Local weights missing. Run scripts/download_model.py first")

    import mlx.core as mx
    from mlx_lm import load
    from specdecode.engine import run

    model, tokenizer = load(str(path))
    if args.dtype == "float32":
        model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
    )
    if len(ids) + args.max_tokens > model.args.max_position_embeddings:
        parser.error("Prompt plus requested output exceeds the model context")
    eos = set(tokenizer.eos_token_ids)
    result = run(model, ids, eos, args.max_tokens, args.mode)
    tokens = result["tokens"]
    if args.check:
        reference = run(model, ids, eos, args.max_tokens, "stock")
        if tokens != reference["tokens"]:
            parser.error("Generated token IDs differed from stock. No output written")
        print("Token IDs matched stock.", file=sys.stderr)
    print(tokenizer.decode(tokens[:-1] if tokens[-1] in eos else tokens))
    print(f"{args.mode} | {len(tokens)} tokens | {result['stop']} | "
          f"{result['seconds']:.3f} s including any first-use compilation", file=sys.stderr)


if __name__ == "__main__":
    main()
