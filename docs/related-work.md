# Related work and decision record

Research checked on 2026-12-05. This is a focused selection of primary sources, not an exhaustive survey or a claim to have reproduced their results.

| Approach | Primary source | Relevance to this project |
|---|---|---|
| Exact speculative decoding | [Leviathan et al., ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html) | Foundational target verification and distribution-preserving sampling. We implement greedy verification only, not the general rejection sampler. |
| Prompt lookup | [Saxena's original repository](https://github.com/apoorvumang/prompt-lookup-decoding) | Replaces neural drafting with token reuse. This is the proposer used here; it is prior art. |
| Dynamic lookahead | [Intel/Hugging Face implementation and discussion](https://huggingface.co/blog/dynamic_speculation_lookahead) | Confidence-driven adaptive draft length already exists. Our controller measures local wall time and includes ordinary-decoding intervals; that engineering distinction is not a novelty proof. |
| Bandit-based adaptation | [BANDITSPEC paper](https://openreview.net/pdf/ac426a53cbecd66cc6ca5d4a5d3b8ad2ec15d5bf.pdf) | Online draft-length optimization is already a research area. We do not claim a new bandit algorithm or reproduce its theoretical guarantees. |
| Learned feature drafting | [EAGLE-3 paper](https://arxiv.org/abs/2503.01840), [official implementation](https://github.com/SafeAILab/EAGLE) | A stronger alternative with specialized trained drafting components. Target weights can remain fixed, but local integration and drafter availability add complexity. Not benchmarked here. |
| MLX implementation | [MLX-LM repository](https://github.com/ml-explore/mlx-lm) | Provides the actual baseline, model, and KV cache primitives. Installed versions and source hashes are recorded rather than relying on mutable upstream main. |
| Target model | [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Original open checkpoint; immutable revision and file hashes in `model.lock.json`. |

## Why this first experiment

Apple Silicon and a short local iteration loop favor MLX. A model-free proposer isolates verification, memory traffic, and policy behavior before adding another model. The selected workload deliberately tests both high reuse and low reuse. A small model is suitable for a reproducible first artifact but is not assumed to be the optimum production target.

No numerical speedup reported in another paper or repository is imported into this project's results. A trained drafter could outperform lookup, and a static length could outperform this controller. Those are empirical questions left to controlled comparisons.
