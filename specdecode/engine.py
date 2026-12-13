"""MLX verifier, cache rollback, and stock MLX-LM baseline.

Only greedy argmax, ordinary trimmable KV caches, batch size one. No sampling,
logit processors, quantization, rotating caches, or cross-request prefix reuse.
"""
import time
import mlx.core as mx
from mlx_lm.generate import generate_step, generation_stream
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache, can_trim_prompt_cache
from .numerical import stock_greedy
from .policy import Lookup, CostController, AcceptanceController, accepted_prefix
from .reuse import ReuseLookup
from .tiled import qwen2_tiled_forward, tiled_limit
from .shadow import verify_with_serial_shadow
from .stable import qwen2_stable_forward, qwen2_projected_forward, qwen2_wavefront_forward


_FORWARDS = {
    'fixed8_stable': qwen2_stable_forward,
    'fixed8_projected': qwen2_projected_forward,
    'fixed8_wavefront': qwen2_wavefront_forward,
    'fixed8_tiled': qwen2_tiled_forward,
    'reuse_tiled': qwen2_tiled_forward,
}
_WIDTHS = {'fixed2': 2, 'fixed4': 4, 'fixed8': 8,
           **{mode: 8 for mode in _FORWARDS if mode.startswith('fixed8')}}


def _controller_choice(controller):
    if isinstance(controller, AcceptanceController):
        return controller.choose(), 'heuristic'
    warming = controller.samples < 4
    waiting = controller.wait
    width = controller.choose()
    if warming:
        return width, 'warmup'
    if waiting:
        return width, 'cooldown'
    if controller.wait:
        return width, 'probe'
    return width, 'explore' if width not in controller.costs else 'exploit'


def run(model, prompt, eos_ids, max_tokens, mode):
    if max_tokens < 1 or not prompt:
        raise ValueError('Nonempty prompt and positive max_tokens required')
    base_mode = mode.removesuffix('_shadow')
    audit = mode != base_mode
    if audit and base_mode not in ('fixed8', *_FORWARDS):
        raise ValueError(mode)
    if base_mode not in ('stock', 'plain', 'adaptive', 'conservative', 'heuristic', 'reuse_tiled', *_WIDTHS):
        raise ValueError(mode)
    forward = _FORWARDS.get(base_mode)
    reuse = base_mode == 'reuse_tiled'
    width = _WIDTHS.get(base_mode, 0)
    if forward is qwen2_tiled_forward:
        limit = tiled_limit(model)
        if reuse:
            width = limit
    reason = 'shadow' if audit else 'reuse' if reuse else 'fixed' if width else 'plain'
    mx.synchronize()
    mx.synchronize(generation_stream)
    mx.reset_peak_memory()
    start = time.perf_counter()
    out, trace = [], []
    first = None
    if mode == 'stock':
        gen = generate_step(mx.array(prompt), model, max_tokens=max_tokens, prefill_step_size=512)
        try:
            for token, _ in gen:
                if first is None:
                    first = time.perf_counter()
                out.append(token)
                if token in eos_ids:
                    break
        finally:
            gen.close()
    else:
        with mx.stream(generation_stream):
            cache = make_prompt_cache(model)
            if not can_trim_prompt_cache(cache):
                raise ValueError('Verifier requires trimmable KV caches')
            # Match stock prefill boundaries, including a separate final token.
            offset = 0
            while len(prompt) - offset > 1:
                n = min(512, len(prompt) - offset - 1)
                model(mx.array(prompt[offset:offset+n])[None], cache=cache)
                mx.eval([c.state for c in cache])
                offset += n
                mx.clear_cache()
            token = int(stock_greedy(model(mx.array(prompt[offset:])[None], cache=cache)[:, -1, :]).item())
            first = time.perf_counter()
            out.append(token)
            if reuse:
                lookup = ReuseLookup(prompt)
                lookup.extend(out)
            else:
                lookup = Lookup(prompt + out) if mode != 'plain' else None
            controller = None
            if mode == 'heuristic':
                controller = AcceptanceController()
            elif mode == 'conservative':
                controller = CostController(margin=0.15, cooldown=16)
            elif mode == 'adaptive':
                controller = CostController()
            while len(out) < max_tokens and out[-1] not in eos_ids:
                step_start = time.perf_counter()
                wanted = width
                if controller is not None:
                    wanted, reason = _controller_choice(controller)
                # Leave space for the correction/bonus token.
                wanted = min(wanted, max_tokens - len(out) - 1)
                chosen = time.perf_counter()
                draft = lookup.propose(wanted) if wanted else []
                # An EOS proposal needs only the prediction at the preceding
                # position. Never commit (or audit) positions beyond EOS.
                for i, t in enumerate(draft):
                    if t in eos_ids:
                        draft = draft[:i]
                        break
                proposed = time.perf_counter()
                shadow = None
                pending = out[-1]
                if audit:
                    shadow = verify_with_serial_shadow(
                        model, cache, pending, draft, block_forward=forward,
                    )
                    accepted, emitted = shadow['accepted'], shadow['emitted']
                    predictions = shadow['block_predictions']
                else:
                    logits = (forward(model, [pending] + draft, cache) if forward and draft else
                              model(mx.array([pending] + draft)[None], cache=cache))
                    predictions = stock_greedy(logits[0]).tolist()
                    accepted = accepted_prefix(draft, predictions)
                    emitted = draft[:accepted] + [predictions[accepted]]
                verified = time.perf_counter()
                # Cache contains old pending token and every proposal. Keep old
                # pending + accepted; correction/bonus remains pending next round.
                if shadow is None:
                    rejected = len(draft) - accepted
                    if rejected and trim_prompt_cache(cache, rejected) != rejected:
                        raise RuntimeError("Verifier could not roll back rejected cache positions")
                out.extend(emitted)
                if reuse:
                    lookup.observe(draft, accepted, emitted, predictions)
                elif lookup is not None:
                    lookup.extend(emitted)
                elapsed = time.perf_counter() - step_start
                observe_start = time.perf_counter()
                if controller is not None:
                    controller.observe(len(draft), accepted, elapsed)
                record = {
                    'reason': reason, 'lookup_seconds': proposed - chosen,
                    'verify_seconds': verified - proposed,
                    'controller_seconds': chosen - step_start + (time.perf_counter() - observe_start),
                    'output_start': len(out) - len(emitted),
                    'policy_wait': getattr(controller, 'wait', 0),
                    'requested': wanted, 'drafted': len(draft), 'accepted': accepted,
                    'emitted': len(emitted), 'seconds': elapsed,
                }
                if reuse:
                    record.update(proposal=lookup.kind if wanted else 'budget', draft_tokens=draft)
                if shadow is not None:
                    difference = shadow['cache_difference']
                    record.update(shadow_audited=shadow['audited'],
                                  shadow_pending_token=pending,
                                  shadow_draft_tokens=draft,
                                  shadow_block_accepted=shadow['block_accepted'],
                                  shadow_first_decision_difference=shadow['first_decision_difference'],
                                  shadow_cache_exact=None if difference is None else difference['exact'],
                                  shadow_cache_max_abs=None if difference is None else difference['max_abs'],
                                  shadow_cache_offset_mismatch=None if difference is None else difference['offset_mismatch'],
                                  shadow_block_seconds=shadow['block_seconds'],
                                  shadow_seconds=shadow['shadow_seconds'])
                trace.append(record)
    # Include queued work in wall time, including stock's one-token lookahead.
    mx.synchronize(generation_stream)
    mx.synchronize()
    end = time.perf_counter()
    total, decode = end-start, end-first
    return {'tokens': out, 'seconds': total, 'ttft_seconds': first-start,
            'decode_seconds': decode, 'tokens_per_second': len(out)/total,
            'decode_tokens_per_second': (len(out)-1)/decode if len(out)>1 else None,
            'peak_memory_bytes': mx.get_peak_memory(), 'trace': trace,
            'stop': 'eos' if out[-1] in eos_ids else 'length'}
