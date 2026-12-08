"""Experimental Qwen2 wavefront verifier using serial-shaped token operations.

Each transformer layer receives every proposed position before the next layer
starts. Within a layer, positions use the same one-token operators and growing
KV cache as serial decoding. This changes scheduling without changing the
per-token arithmetic shape; GPU parity and speed must still be measured.
"""

import mlx.core as mx
from mlx_lm.models.cache import KVCache
from mlx_lm.models.activations import swiglu


def qwen2_stable_forward(model, tokens, cache):
    inner = _validated_model(model, tokens, cache)

    # Embedding, RMSNorm, projections, attention, MLP and final head all see
    # shape (1, 1, hidden), as they do in the serial target path. Layer-local
    # cache updates preserve causal order. A layer's inputs are already fully
    # determined by the preceding layer, so its token operations can be queued
    # together before moving to the next layer.
    hidden = [inner.embed_tokens(mx.array([[token]])) for token in tokens]
    for layer, layer_cache in zip(inner.pipeline_layers, cache, strict=True):
        hidden = [layer(h, None, layer_cache) for h in hidden]
    return _serial_head(model, inner, hidden)


def _validated_model(model, tokens, cache):
    inner = getattr(model, "model", None)
    if (inner is None or type(inner).__name__ != "Qwen2Model" or
            inner.pipeline_size != 1 or len(cache) != len(inner.pipeline_layers) or
            not all(type(c) is KVCache for c in cache)):
        raise ValueError("Stable verifier requires unsharded Qwen2 and ordinary KVCache")
    if not tokens:
        raise ValueError("Stable verifier requires at least one token")
    return inner


def _serial_head(model, inner, hidden):
    hidden = [inner.norm(h) for h in hidden]
    head = (inner.embed_tokens.as_linear if model.args.tie_word_embeddings
            else model.lm_head)
    return mx.concatenate([head(h) for h in hidden], axis=1)


def _combined_qkv(attn):
    """One cached Q/K/V matrix, preserving a one-token matrix input."""
    combined = getattr(attn, "_specdecode_qkv", None)
    if combined is None:
        weight = mx.concatenate([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], axis=0)
        bias = mx.concatenate([attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias])
        mx.eval(weight, bias)
        combined = weight, bias
        attn._specdecode_qkv = combined
    return combined


def _combined_gate_up(mlp):
    weight = getattr(mlp, "_specdecode_gate_up", None)
    if weight is None:
        weight = mx.concatenate([mlp.gate_proj.weight, mlp.up_proj.weight], axis=0)
        mx.eval(weight)
        mlp._specdecode_gate_up = weight
    return weight


def _one_token_mlp(layer, hidden):
    mlp = layer.mlp
    width = mlp.gate_proj.weight.shape[0]
    gate_up = layer.post_attention_layernorm(hidden) @ _combined_gate_up(mlp).T
    return mlp.down_proj(swiglu(gate_up[..., :width], gate_up[..., width:]))


def qwen2_projected_forward(model, tokens, cache):
    """Batch only Q/K/V projections; retain serial-shaped attention and MLP.

    Batched projections are an empirical candidate: BF16 matmul kernels may
    change their rounding with shape. The paired shadow must prove that all
    committed K/V positions and decisions match before use as an optimization.
    """
    inner = _validated_model(model, tokens, cache)
    hidden = [inner.embed_tokens(mx.array([[token]])) for token in tokens]
    for layer, layer_cache in zip(inner.pipeline_layers, cache, strict=True):
        attn = layer.self_attn
        normalized = mx.concatenate([layer.input_layernorm(h) for h in hidden], axis=1)
        length = len(hidden)
        queries = attn.q_proj(normalized).reshape(1, length, attn.n_heads, -1).transpose(0, 2, 1, 3)
        keys = attn.k_proj(normalized).reshape(1, length, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = attn.v_proj(normalized).reshape(1, length, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        updated = []
        for i, h in enumerate(hidden):
            q = attn.rope(queries[:, :, i:i+1, :], offset=layer_cache.offset)
            k = attn.rope(keys[:, :, i:i+1, :], offset=layer_cache.offset)
            k, v = layer_cache.update_and_fetch(k, values[:, :, i:i+1, :])
            response = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=None)
            response = attn.o_proj(response.transpose(0, 2, 1, 3).reshape(1, 1, -1))
            intermediate = h + response
            updated.append(intermediate + layer.mlp(layer.post_attention_layernorm(intermediate)))
        hidden = updated
    return _serial_head(model, inner, hidden)


def qwen2_wavefront_forward(model, tokens, cache):
    """Use serial-shaped arithmetic with one cache append per layer.

    A layer's inputs are fixed before it runs. Its one-token Q/K/V projections
    can therefore be queued independently, written together to the layer KV
    cache, and read through causal prefixes by one-token attention kernels.
    This candidate must pass the paired cache and token audit on actual Metal.
    """
    inner = _validated_model(model, tokens, cache)
    hidden = [inner.embed_tokens(mx.array([[token]])) for token in tokens]
    for layer, layer_cache in zip(inner.pipeline_layers, cache, strict=True):
        attn = layer.self_attn
        qkv_weight, qkv_bias = _combined_qkv(attn)
        q_size = attn.q_proj.weight.shape[0]
        k_size = attn.k_proj.weight.shape[0]
        initial = layer_cache.offset
        normalized = [layer.input_layernorm(h) for h in hidden]
        projected = []
        for i, h in enumerate(normalized):
            qkv = mx.addmm(qkv_bias, h, qkv_weight.T)
            q = qkv[..., :q_size].reshape(1, 1, attn.n_heads, -1).transpose(0, 2, 1, 3)
            k = qkv[..., q_size:q_size+k_size].reshape(1, 1, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            v = qkv[..., q_size+k_size:].reshape(1, 1, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            projected.append((attn.rope(q, offset=initial+i),
                              attn.rope(k, offset=initial+i), v))
        keys, values = layer_cache.update_and_fetch(
            mx.concatenate([p[1] for p in projected], axis=2),
            mx.concatenate([p[2] for p in projected], axis=2),
        )
        updated = []
        for i, (h, (q, _, _)) in enumerate(zip(hidden, projected, strict=True)):
            upto = initial + i + 1
            response = mx.fast.scaled_dot_product_attention(
                q, keys[..., :upto, :], values[..., :upto, :],
                scale=attn.scale, mask=None,
            )
            response = attn.o_proj(response.transpose(0, 2, 1, 3).reshape(1, 1, -1))
            intermediate = h + response
            updated.append(intermediate + _one_token_mlp(layer, intermediate))
        hidden = updated
    return _serial_head(model, inner, hidden)
