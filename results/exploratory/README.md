# Superseded measurements

These runs predate the explicit `mx.synchronize(generation_stream)` timer fix. They synchronized only MLX's default stream. The stock generator can enqueue work on its dedicated stream, so these wall times must not be used for final performance claims. Token-parity observations remain useful.

- `bf16-default-stream/`: complete 180-row exploratory run; retains its raw data, source snapshot, original summaries, and audit.
- `fp32-interrupted/`: intentionally interrupted after discovering the timer issue; incomplete and not suitable for aggregate reporting.

The pilot directories at `../pilot/` and `../pilot-fp32/` have the same timing caveat. Use the corrected full runs at `../bf16/` and `../fp32/` for the report. Historical metadata and raw data have not been edited.
