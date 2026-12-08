# One-time Mac GPU worker

This process bridges the sandbox boundary: the agent edits the project and
queues experiment descriptions, while a normal Mac Terminal runs MLX with
Metal. It does not expose a server or accept shell commands. It executes only
the pinned benchmark, artifact audit, and report scripts, with allowlisted
modes and bounded token/repeat counts. Run names cannot contain paths.

Start once from a **normal Mac Terminal** and leave that window open:

```bash
cd /Users/pit/Documents/Developer/llmOptimization
.venv/bin/python scripts/gpu_worker.py
```

The worker checks the GPU at startup. It watches
`results/gpu-worker/jobs/*.json` and writes status and logs under
`results/gpu-worker/`. Each benchmark writes a new immutable directory under
`results/bf16-diagnostics/`; the worker runs the source audit and shadow
report after it. Benchmark exit status 2 means token divergence and is still
audited. A source change **during** a run marks that result invalid.

The first queued job is a short calibration smoke check. Once it completes,
the agent can read its status, update code, and enqueue further jobs without
another Terminal command. Stop the worker at any time with **Control-C**.
Do not run two workers on the same queue. Runs use GPU time and may heat the
Mac; results still need paired repeats, host controls and fresh evaluation
before a performance claim.
