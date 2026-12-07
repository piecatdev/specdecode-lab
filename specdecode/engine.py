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
from .shadow import verify_with_serial_shadow
from .stable import qwen2_stable_forward, qwen2_projected_forward, qwen2_wavefront_forward


def run(model, prompt, eos_ids, max_tokens, mode):
    if max_tokens < 1 or not prompt:
        raise ValueError('Nonempty prompt and positive max_tokens required')
    fixed_width = {'fixed2': 2, 'fixed4': 4, 'fixed8': 8,
                   'fixed8_shadow': 8, 'fixed8_stable': 8, 'fixed8_stable_shadow': 8,
                   'fixed8_projected': 8, 'fixed8_projected_shadow': 8,
                   'fixed8_wavefront': 8, 'fixed8_wavefront_shadow': 8}
    if mode not in ('stock', 'plain', 'adaptive', 'conservative', 'heuristic', *fixed_width):
        raise ValueError(mode)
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
            lookup = Lookup(prompt + out) if mode != 'plain' else None
            controller = (AcceptanceController() if mode == 'heuristic' else CostController(margin=0.15,cooldown=16) if mode == 'conservative' else CostController())
            controlled = mode in ('adaptive','conservative','heuristic')
            while len(out) < max_tokens and out[-1] not in eos_ids:
                step_start = time.perf_counter()
                wait_before = getattr(controller,'wait',0)
                samples_before = getattr(controller,'samples',0)
                wanted = controller.choose() if controlled else fixed_width.get(mode, 0)
                reason = ('shadow' if mode.endswith('_shadow') else 'heuristic' if mode == 'heuristic' else 'fixed' if mode in fixed_width else 'plain' if mode == 'plain' else 'warmup' if samples_before < 4 else 'cooldown' if wait_before else 'probe' if controller.wait else 'explore' if wanted not in controller.costs else 'exploit')
                # Leave space for the correction/bonus token.
                wanted = min(wanted, max_tokens - len(out) - 1)
                chosen = time.perf_counter()
                draft = lookup.propose(wanted) if wanted else []
                proposed = time.perf_counter()
                shadow = None
                pending = out[-1]
                if mode.endswith('_shadow'):
                    shadow = verify_with_serial_shadow(
                        model, cache, pending, draft,
                        block_forward=(qwen2_stable_forward if mode == 'fixed8_stable_shadow' else
                                       qwen2_projected_forward if mode == 'fixed8_projected_shadow' else
                                       qwen2_wavefront_forward if mode == 'fixed8_wavefront_shadow' else None),
                    )
                    accepted, emitted = shadow['accepted'], shadow['emitted']
                else:
                    forward = (qwen2_stable_forward if mode == 'fixed8_stable' else
                               qwen2_projected_forward if mode == 'fixed8_projected' else
                               qwen2_wavefront_forward if mode == 'fixed8_wavefront' else None)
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
                    if rejected:
                        assert trim_prompt_cache(cache, rejected) == rejected
                for i, t in enumerate(emitted):
                    if t in eos_ids:
                        emitted = emitted[:i+1]
                        break
                out.extend(emitted)
                if lookup is not None:
                    lookup.extend(emitted)
                elapsed = time.perf_counter() - step_start
                observe_start = time.perf_counter()
                if controlled:
                    controller.observe(len(draft), accepted, elapsed)
                record = {'reason':reason, 'lookup_seconds':proposed-chosen, 'verify_seconds':verified-proposed, 'controller_seconds':chosen-step_start+time.perf_counter()-observe_start, 'output_start':len(out)-len(emitted), 'policy_wait':getattr(controller,'wait',0), 'requested': wanted, 'drafted': len(draft), 'accepted': accepted, 'emitted': len(emitted), 'seconds': elapsed}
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
