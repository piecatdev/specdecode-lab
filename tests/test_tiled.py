"""Numerical checks on Metal. Set SPECDECODE_MODEL_TESTS=1 for the local checkpoint."""

import copy
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
import pytest

from specdecode.engine import run
from specdecode.tiled import tiled_linear, qwen2_tiled_forward


@pytest.mark.parametrize("inputs, outputs, bias", [
    (1536, 256, True), (1536, 1536, False), (1536, 8960, False), (8960, 1536, False),
])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_projection_matches_one_token_gemv(inputs, outputs, bias, dtype):
    mx.random.seed(611)
    layer = nn.Linear(inputs, outputs, bias=bias)
    layer.set_dtype(dtype)
    x = mx.random.normal((1, 27, inputs)).astype(dtype)
    serial = mx.concatenate([layer(x[:, i:i+1]) for i in range(27)], axis=1)
    for length in (2, 3, 4, 5, 8, 9, 15, 16, 27):
        block = tiled_linear(x[:, :length], layer)
        assert mx.array_equal(block.view(mx.uint8), serial[:, :length].view(mx.uint8)).item()


def test_reject_unsupported_shape_or_precision():
    with pytest.raises(ValueError, match="aligned"):
        tiled_linear(mx.zeros((1, 3, 128), mx.float16), nn.Linear(128, 256))
    layer = nn.Linear(127, 256)
    layer.set_dtype(mx.bfloat16)
    with pytest.raises(ValueError, match="aligned"):
        tiled_linear(mx.zeros((1, 4, 127), mx.bfloat16), layer)
    with pytest.raises(ValueError, match="Qwen2.5"):
        run(object(), [1], set(), 1, "reuse_tiled")


@pytest.fixture(scope="module", params=[mx.bfloat16, mx.float32])
def checkpoint(request):
    if os.environ.get("SPECDECODE_MODEL_TESTS") != "1":
        pytest.skip("Optional pinned Qwen2.5-1.5B integration test")
    model, _ = load(str(Path(__file__).resolve().parents[1] / "models/target"))
    model.set_dtype(request.param)
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("offset", [1, 253, 509, 755, 1020, 2050])
def test_tiled_full_logits_cache_and_rollback(checkpoint, offset):
    """Include allocation edges, partial tiles and MLX attention transitions."""
    mx.random.seed(900 + offset)
    model = checkpoint
    cache = make_prompt_cache(model)
    model(mx.random.randint(0, 151000, (1, offset)), cache=cache)
    mx.eval([c.state for c in cache])
    tokens = mx.random.randint(0, 151000, (27,)).tolist()
    serial = copy.deepcopy(cache)
    expected = mx.concatenate([model(mx.array([[t]]), cache=serial) for t in tokens], axis=1)
    mx.eval(expected)
    for length in (2, 4, 7, 8, 9, 15, 16, 27):
        candidate = copy.deepcopy(cache)
        observed = qwen2_tiled_forward(model, tokens[:length], candidate)
        assert mx.array_equal(observed.view(mx.uint8), expected[:, :length].view(mx.uint8)).item()
        checks = []
        for a, b in zip(candidate, serial, strict=True):
            assert a.offset == offset + length
            for field in ("keys", "values"):
                x, y = (getattr(c, field)[..., :a.offset, :].view(mx.uint8)
                        for c in (a, b))
                checks.append(mx.array_equal(x, y))
        assert mx.all(mx.stack(checks)).item()
        # Roll back, then replace the rejected suffix with a different token.
        keep = length // 2
        assert trim_prompt_cache(candidate, length - keep) == length - keep
        reference = copy.deepcopy(serial)
        assert trim_prompt_cache(reference, len(tokens) - keep) == len(tokens) - keep
        correction = mx.array([[tokens[keep] + 1]])
        assert mx.array_equal(model(correction, cache=candidate),
                              model(correction, cache=reference)).item()
