"""Select reproducible live BF16 block/serial counterexamples from a shadow run."""


def select_shadow_case(rows, metadata, kind="either"):
    if kind not in ("either", "decision", "cache"):
        raise ValueError(f"Unknown divergence kind: {kind}")
    stock = {(row["id"], row["repeat"]): row for row in rows if row["mode"] == "stock"}
    candidates = []
    for row in rows:
        if row["mode"] != "fixed8_shadow":
            continue
        key = (row["id"], row["repeat"])
        if key not in stock:
            raise ValueError(f"Missing paired stock run: {key}")
        reference = stock[key]["tokens"]
        for round_index, trace in enumerate(row["trace"]):
            if not trace.get("shadow_audited"):
                continue
            decision = trace.get("shadow_first_decision_difference") is not None
            cache = trace.get("shadow_cache_exact") is False
            if not ((kind in ("either", "decision") and decision) or
                    (kind in ("either", "cache") and cache)):
                continue
            offset = trace["output_start"]
            # The stock continuation must describe the same serial starting
            # state. A divergence before this round invalidates attribution.
            if row["tokens"][:offset] != reference[:offset]:
                continue
            if "shadow_draft_tokens" not in trace:
                raise ValueError("Shadow run lacks draft tokens; rerun with the current engine")
            prompt = metadata["prompt_tokens"][row["id"]]
            pending = prompt[-1] if offset == 0 else row["tokens"][offset-1]
            if trace["shadow_pending_token"] != pending:
                raise ValueError("Recorded pending token conflicts with serial prefix")
            draft = trace["shadow_draft_tokens"]
            if len(draft) != trace["drafted"]:
                raise ValueError("Recorded draft length conflicts with round trace")
            candidates.append({
                "id": row["id"], "repeat": row["repeat"], "round": round_index,
                "offset": offset, "prompt": prompt, "continuation": reference,
                "pending": pending, "draft": draft,
                "decision_difference": trace.get("shadow_first_decision_difference"),
                "cache_difference": cache,
            })
    if not candidates:
        raise ValueError(f"No replayable {kind} divergence in this shadow run")
    return min(candidates, key=lambda case: (case["offset"], case["id"], case["repeat"], case["round"]))
