"""Serial shadow of a speculative round, with cache-state comparison.

The serial branch is authoritative. A block branch starts from a deep copy of
the same cache and exists only to locate numerical differences. This is a
correctness/cost control, not an accelerated decoding mode.
"""

import copy
import math
import time

import mlx.core as mx
from mlx_lm.models.cache import trim_prompt_cache

from .numerical import stock_greedy
from .policy import accepted_prefix


def _active_cache_difference(serial_cache, block_cache, start):
    """Compare newly committed K/V positions, excluding allocated unused tails."""
    if start is None:
        return None
    differences, matches = [], []
    for serial, block in zip(serial_cache, block_cache, strict=True):
        if not all(hasattr(c, name) for c in (serial, block) for name in ("keys", "values", "offset")):
            return None
        if serial.offset != block.offset or serial.offset <= start:
            return {"exact": False, "max_abs": None, "offset_mismatch": True}
        for name in ("keys", "values"):
            a = getattr(serial, name)[..., start:serial.offset, :]
            b = getattr(block, name)[..., start:block.offset, :]
            if a.shape != b.shape or a.dtype != b.dtype:
                return {"exact": False, "max_abs": None, "offset_mismatch": True}
            matches.append(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)))
            differences.append(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))
    # One GPU synchronization for every layer's K/V. A numerical max alone
    # misses signed zero and Python max(0.0, NaN) can mask invalid values.
    exact = mx.all(mx.stack(matches))
    maximum = mx.max(mx.stack(differences))
    mx.eval(exact, maximum)
    delta = maximum.item()
    finite = math.isfinite(delta)
    return {"exact": finite and bool(exact.item()), "max_abs": delta if finite else None,
            "offset_mismatch": False}


def verify_with_serial_shadow(model, cache, pending, draft, block_forward=None):
    """Return the serial token decision and diagnostic differences.

    `cache` is changed only by serial target steps. A correction/bonus token
    remains pending, so the resulting cache contains pending + accepted draft
    positions, exactly as an ordinary serial decoder would at this boundary.
    """
    start = time.perf_counter()
    before = getattr(cache[0], "offset", None)
    if draft:
        block_cache = copy.deepcopy(cache)
        block_logits = (block_forward(model, [pending] + draft, block_cache)
                        if block_forward else model(mx.array([pending] + draft)[None], cache=block_cache))
        block_predictions = stock_greedy(block_logits[0]).tolist()
        block_accepted = accepted_prefix(draft, block_predictions)
        block_seconds = time.perf_counter() - start
    else:
        block_cache = None
        block_predictions = []
        block_accepted = None
        block_seconds = 0.0

    serial_predictions = []
    accepted = 0
    for index, token in enumerate([pending] + draft):
        prediction = int(stock_greedy(model(mx.array([[token]]), cache=cache)[:, -1, :]).item())
        serial_predictions.append(prediction)
        if index < len(draft) and prediction == draft[index]:
            accepted += 1
        else:
            break
    emitted = draft[:accepted] + [serial_predictions[-1]]

    first_decision_difference = None
    cache_difference = None
    if block_cache is not None:
        first_decision_difference = next(
            (i for i, (a, b) in enumerate(zip(block_predictions, serial_predictions)) if a != b), None
        )
        # Match the serial cache's committed length before comparing K/V.
        rejected = len(draft) - accepted
        if rejected and trim_prompt_cache(block_cache, rejected) != rejected:
            raise RuntimeError("Block cache could not be trimmed for shadow comparison")
        cache_difference = _active_cache_difference(cache, block_cache, before)

    return {
        "accepted": accepted, "emitted": emitted,
        "block_accepted": block_accepted,
        "block_predictions": block_predictions,
        "first_decision_difference": first_decision_difference,
        "cache_difference": cache_difference,
        "block_seconds": block_seconds,
        "shadow_seconds": time.perf_counter() - start,
        "audited": bool(draft),
    }
