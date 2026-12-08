"""Experimental multi-token BF16 GEMV with a serial-shaped reduction per row.

Eight independent SIMD groups cover 32 output rows for each proposal token.
Parity has been measured on the pinned Qwen2 down projection; each additional
projection still needs its own GPU audit.
"""

import mlx.core as mx


_SOURCE = r"""
    uint row0 = threadgroup_position_in_grid.x * 32 + simdgroup_index_in_threadgroup * 4;
    uint token = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    if (row0 >= O) return;
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint col0 = lane * 4;
    for (uint base = 0; base < K; base += 128) {
        for (uint tm = 0; tm < 4; tm++) {
            for (uint tn = 0; tn < 4; tn++) {
                uint col = base + col0 + tn;
                float v = col < K ? float(x[token * K + col]) : 0.0f;
                float w = col < K ? float(weight[(row0 + tm) * K + col]) : 0.0f;
                result[tm] = metal::fma(w, v, result[tm]);
            }
        }
    }
    for (uint tm = 0; tm < 4; tm++) {
        for (uint step = 16; step >= 1; step >>= 1) {
            result[tm] += simd_shuffle_down(result[tm], step);
        }
    }
    if (lane == 0) {
        for (uint tm = 0; tm < 4; tm++) {
            y[token * O + row0 + tm] = T(result[tm]);
        }
    }
"""

_GEMV = mx.fast.metal_kernel(
    name="specdecode_serial_gemv_bm8",
    input_names=["x", "weight"], output_names=["y"], source=_SOURCE,
)


def batched_serial_gemv(x, weight):
    if x.ndim != 3 or x.shape[1] != 1 or weight.ndim != 2 or x.shape[2] != weight.shape[1]:
        raise ValueError("Expected (tokens, 1, input) and (output, input)")
    if x.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16 or weight.shape[0] % 32:
        raise ValueError("BF16 and output dimension divisible by 32 required")
    outputs = _GEMV(
        inputs=[x, weight], template=[("T", mx.bfloat16), ("K", x.shape[2]), ("O", weight.shape[0])],
        grid=((weight.shape[0] // 32) * 256, x.shape[0], 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(x.shape[0], 1, weight.shape[0])],
        output_dtypes=[mx.bfloat16],
    )
    return outputs[0]
