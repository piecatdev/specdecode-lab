"""Describe observed verifier cost and acceptance by actual block width.

This is an observational analysis of existing V2 traces. It does not infer a
counterfactual speedup from rounds executed by different modes or prompts.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics as st


WIDTHS = (1, 2, 4, 8)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["mode"] == "stock":
            continue
        for trace in row["trace"]:
            width = trace["drafted"]
            if width in WIDTHS:
                groups[(row["mode"], width)].append((row["id"], trace))
    result = []
    for (mode, width), entries in sorted(groups.items()):
        traces = [t for _, t in entries]
        verify = [t["verify_seconds"] for t in traces]
        round_times = [t["seconds"] for t in traces]
        accepted = sum(t["accepted"] for t in traces)
        drafted = sum(t["drafted"] for t in traces)
        emitted = sum(t["emitted"] for t in traces)
        result.append({
            "mode": mode, "actual_width": width, "rounds": len(traces),
            "prompts": len({i for i, _ in entries}),
            "accepted": accepted, "drafted": drafted,
            "acceptance_fraction": accepted / drafted,
            "emitted": emitted,
            "mean_emitted_per_round": emitted / len(traces),
            "median_verify_ms": 1000 * st.median(verify),
            "median_round_ms": 1000 * st.median(round_times),
            "total_verify_seconds": sum(verify),
            "verify_ms_per_emitted_token": 1000 * sum(verify) / emitted,
        })
    return result


def report(data, source):
    lines = [
        "# Verification cost by actual proposal width", "",
        f"Source: `{source}`. Width is the number of proposals **actually sent** to the target;",
        "the target forward also receives the last committed token (shape = width + 1).",
        "Lookup misses and policy-selected ordinary steps have width zero and are excluded.",
        "Verification time includes materializing predictions; round time also includes lookup,",
        "cache rollback, and output handling, but not full-request prefill. The recorded",
        "round timer ends before the controller's subsequent observation update.", "",
        "These are observed, selected rounds with different prompt mixes and positions.",
        "Do not interpret differences between widths or modes as causal speedups.",
        "In particular, width 1 in fixed-8 occurs near output caps and is not a representative",
        "one-token baseline. Use `scripts/profile_verification.py` for paired width costs.", "",
        "| Mode | Actual width | Rounds / prompts | Verify median ms | Round median ms | Accepted / drafted | Emitted / round | Verify ms / emitted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data:
        lines.append(
            f"| {row['mode']} | {row['actual_width']} | {row['rounds']} / {row['prompts']} "
            f"| {row['median_verify_ms']:.2f} | {row['median_round_ms']:.2f} "
            f"| {row['accepted']}/{row['drafted']} ({row['acceptance_fraction']:.1%}) "
            f"| {row['mean_emitted_per_round']:.2f} | {row['verify_ms_per_emitted_token']:.2f} |"
        )
    lines += ["", "The final ratio accounts only for measured verifier time, not total latency."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("results/v2/evaluation/raw.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/analysis-v2"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.raw.read_text().splitlines()]
    if not rows or any("trace" not in row for row in rows):
        parser.error("Expected nonempty benchmark rows with round traces")
    data = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "verification-costs.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.output / "verification-costs.md").write_text(report(data, args.raw))
    print(f"Analyzed {len(rows)} rows; wrote {len(data)} mode/width groups to {args.output}")


if __name__ == "__main__":
    main()
