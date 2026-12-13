"""Experimental BF16/FP32 Qwen2 verifier for the pinned MLX Metal backend.

Tile the token axis *inside* each SIMD group. A lane can reuse four weights
for multiple queries while accumulating each dot product independently in
the order of MLX's one-row GEMV. Keep this separate from the historical
fixed8_wavefront kernel for paired comparisons.
"""

import mlx.core as mx
from mlx_lm.models.activations import swiglu

from .stable import _validated_model


_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint nt = (x_shape[1] + B - 1) / B;
    const uint group = INTERLEAVE ? threadgroup_position_in_grid.x / nt : threadgroup_position_in_grid.x;
    const uint tile = INTERLEAVE ? threadgroup_position_in_grid.x % nt : threadgroup_position_in_grid.y;
    const uint row = (group * 8 + simdgroup_index_in_threadgroup) * R;
    const uint tok = tile * B;
    const uint length = x_shape[1];
    if (row >= O) return;
    float acc[R][B] = {};
    // K is a multiple of 128, so each lane reads four adjacent elements.
    #pragma clang loop unroll(disable)
    for (uint col = lane * 4; col < K; col += 128) {
        float4 v[B];
        #pragma unroll
        for (uint i = 0; i < B; i++) {
            // Duplicate a valid row in a partial tile. Never store its result.
            uint pos = min(tok + i, length - 1);
            v[i] = float4(*reinterpret_cast<const device metal::vec<T, 4>*>(x + pos*K + col));
        }
        #pragma unroll
        for (uint j = 0; j < R; j++) {
            float4 w = float4(*reinterpret_cast<const device metal::vec<T, 4>*>(weight + (row+j)*K + col));
            #pragma unroll
            for (uint i = 0; i < B; i++) {
                #pragma unroll
                for (uint t = 0; t < 4; t++) {
                    acc[j][i] = metal::fma(w[t], v[i][t], acc[j][i]);
                }
            }
        }
    }
    #pragma unroll
    for (uint j = 0; j < R; j++) {
        #pragma unroll
        for (uint i = 0; i < B; i++) {
            float sum = acc[j][i];
            #pragma unroll
            for (uint step = 16; step >= 1; step >>= 1)
                sum += simd_shuffle_down(sum, step);
            if (lane == 0 && tok + i < length) {
                // MLX addmm adds the bias before the only BF16 rounding.
                if (BIAS) sum += float(bias[row+j]);
                y[(tok+i)*O+row+j] = T(sum);
            }
        }
    }
"""

_TILED = mx.fast.metal_kernel(
    name="specdecode_tiled_gemv", input_names=["x", "weight", "bias"],
    output_names=["y"], source=_SOURCE,
)


def tiled_limit(model):
    """Validate the tested architecture and reserve a lane for the pending token."""
    args = getattr(model, "args", None)
    if (getattr(args, "model_type", None) != "qwen2" or args.hidden_size != 1536 or
            args.num_attention_heads != 12 or args.num_key_value_heads != 2 or
            args.intermediate_size != 8960 or args.vocab_size != 151936 or
            args.num_hidden_layers != 28 or not args.tie_word_embeddings or
            model.model.embed_tokens.weight.dtype not in (mx.bfloat16, mx.float32)):
        raise ValueError("Tiled verification requires BF16 or FP32 Qwen2.5-1.5B")
    # Three tiles at most. Larger speculative blocks rarely offset their cost.
    return 26 if model.model.embed_tokens.weight.dtype == mx.bfloat16 else 14


def tiled_linear(x, layer):
    """Apply a dense Linear or tied Embedding as a serial-order projection."""
    weight = layer.weight
    bias = layer.get("bias")
    if x.ndim != 3 or x.shape[0] != 1 or weight.ndim != 2:
        raise ValueError("Expected (1, tokens, input) activations and a weight matrix")
    _, length, dim = x.shape
    out, width = weight.shape
    if (not length or not dim or not out or dim != width or dim % 128 or out % 32 or
            x.dtype not in (mx.bfloat16, mx.float32) or weight.dtype != x.dtype or
            (bias is not None and (bias.shape != (out,) or bias.dtype != x.dtype))):
        raise ValueError("Tiled verifier requires aligned BF16 or FP32 projections")
    # A full fixed-8 block includes its pending token. FP32 benefits from
    # smaller tiles with neighboring groups reading the same weight rows.
    interleave = x.dtype == mx.float32
    tile = 5 if interleave else (4 if length <= 4 else 9)
    rows = 2
    groups = out // (8 * rows)
    tiles = (length + tile - 1) // tile
    gx, gy = (groups * tiles, 1) if interleave else (groups, tiles)
    return _TILED(
        inputs=[x, weight, x if bias is None else bias],
        template=[("T", x.dtype), ("INTERLEAVE", interleave), ("K", dim), ("O", out), ("B", tile), ("R", rows),
                  ("BIAS", bias is not None)],
        grid=(gx * 256, gy, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, length, out)], output_dtypes=[x.dtype],
    )[0]


def _prefix_attention(q, keys, values, start, scale):
    # Larger query blocks can switch to a different attention implementation.
    # Keep short causal slices and use single queries for long contexts where
    # MLX may switch reduction strategy even within one proposal.
    length = q.shape[2]
    stride = 4 if start + length <= 768 else 1
    parts = []
    for i in range(0, length, stride):
        end = min(i + stride, length)
        parts.append(mx.fast.scaled_dot_product_attention(
            q[:, :, i:end, :], keys[:, :, :start+end, :], values[:, :, :start+end, :],
            scale=scale, mask="causal" if end - i > 1 else None,
        ))
    return mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]


def qwen2_tiled_forward(model, tokens, cache):
    inner = _validated_model(model, tokens, cache)
    length = len(tokens)
    h = inner.embed_tokens(mx.array([tokens]))
    for layer, c in zip(inner.pipeline_layers, cache, strict=True):
        a = layer.self_attn
        x = layer.input_layernorm(h)
        q = tiled_linear(x, a.q_proj).reshape(1, length, a.n_heads, -1).transpose(0, 2, 1, 3)
        k = tiled_linear(x, a.k_proj).reshape(1, length, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = tiled_linear(x, a.v_proj).reshape(1, length, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
        start = c.offset
        q = a.rope(q, offset=start)
        keys, values = c.update_and_fetch(a.rope(k, offset=start), v)
        response = _prefix_attention(q, keys, values, start, a.scale)
        h = h + tiled_linear(response.transpose(0, 2, 1, 3).reshape(1, length, -1), a.o_proj)
        x = layer.post_attention_layernorm(h)
        mlp = layer.mlp
        gated = swiglu(tiled_linear(x, mlp.gate_proj), tiled_linear(x, mlp.up_proj))
        h = h + tiled_linear(gated, mlp.down_proj)
    return tiled_linear(inner.norm(h), inner.embed_tokens)
