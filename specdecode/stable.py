"""Experimental Qwen2 wavefront verifier using serial-shaped token operations.

Each transformer layer receives every proposed position before the next layer
starts. Within a layer, positions use the same one-token operators and growing
KV cache as serial decoding. This changes scheduling without changing the
per-token arithmetic shape; GPU parity and speed must still be measured.
"""

import mlx.core as mx
from mlx_lm.models.cache import KVCache


def qwen2_stable_forward(model, tokens, cache):
    inner = getattr(model, "model", None)
    if (inner is None or type(inner).__name__ != "Qwen2Model" or
            inner.pipeline_size != 1 or len(cache) != len(inner.pipeline_layers) or
            not all(type(c) is KVCache for c in cache)):
        raise ValueError("Stable verifier requires unsharded Qwen2 and ordinary KVCache")
    if not tokens:
        raise ValueError("Stable verifier requires at least one token")

    # Embedding, RMSNorm, projections, attention, MLP and final head all see
    # shape (1, 1, hidden), as they do in the serial target path. Layer-local
    # cache updates preserve causal order. A layer's inputs are already fully
    # determined by the preceding layer, so its token operations can be queued
    # together before moving to the next layer.
    hidden = [inner.embed_tokens(mx.array([[token]])) for token in tokens]
    for layer, layer_cache in zip(inner.pipeline_layers, cache, strict=True):
        hidden = [layer(h, None, layer_cache) for h in hidden]
    hidden = [inner.norm(h) for h in hidden]
    head = (inner.embed_tokens.as_linear if model.args.tie_word_embeddings
            else model.lm_head)
    return mx.concatenate([head(h) for h in hidden], axis=1)
