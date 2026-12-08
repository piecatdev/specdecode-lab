"""Experimental multi-token BF16 GEMV with a serial-shaped reduction per row.

The reduction geometry mirrors one MLX Metal GEMV variant (8 SIMD groups,
4 adjacent input values per lane, 4 output rows per threadgroup). Exactness
against the pinned stock kernel is an empirical gate, not an assumption.
"""

import mlx.core as mx


_SOURCE = r"""
    uint row0 = threadgroup_position_in_grid.x * 4;
    uint token = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    if (row0 >= O) return;
    threadgroup float partial[32];
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint col0 = (sg * 32 + lane) * 4;
    for (uint base = 0; base < K; base += 1024) {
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
        for (uint tm = 0; tm < 4; tm++) partial[sg * 4 + tm] = result[tm];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        for (uint tm = 0; tm < 4; tm++) {
            float value = result[tm];
            for (uint other = 1; other < 8; other++) value += partial[other * 4 + tm];
            y[token * O + row0 + tm] = T(value);
        }
    }
"""

_GEMV = mx.fast.metal_kernel(
    name="specdecode_serial_gemv_bn8",
    input_names=["x", "weight"], output_names=["y"], source=_SOURCE,
)


def batched_serial_gemv(x, weight):
    if x.ndim != 3 or x.shape[1] != 1 or weight.ndim != 2 or x.shape[2] != weight.shape[1]:
        raise ValueError("Expected (tokens, 1, input) and (output, input)")
    if x.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16 or weight.shape[0] % 4:
        raise ValueError("BF16 and output dimension divisible by four required")
    outputs = _GEMV(
        inputs=[x, weight], template=[("T", mx.bfloat16), ("K", x.shape[2]), ("O", weight.shape[0])],
        grid=((weight.shape[0] // 4) * 256, x.shape[0], 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(x.shape[0], 1, weight.shape[0])],
        output_dtypes=[mx.bfloat16],
    )
    return outputs[0]
