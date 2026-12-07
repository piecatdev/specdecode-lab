"""Greedy target sampling used by the pinned MLX-LM baseline."""

import mlx.core as mx


def stock_greedy(logits):
    """Normalize logits before argmax, preserving the stock sampler path."""
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.argmax(logprobs, axis=-1)
