"""Summarize paired GPU shape costs without inventing draft acceptance."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics as st


def summarize(rows):
    pairs = defaultdict(dict)
    for r in rows:
        key = (r["id"], r["offset"], r["repeat"])
        if r["width"] in pairs[key]:
            raise ValueError(f"Duplicate width in paired block: {key}")
        pairs[key][r["width"]] = r
    widths = (0, 1, 2, 4, 8)
    if not pairs or any(set(p) != set(widths) for p in pairs.values()):
        raise ValueError("Incomplete paired width profile")
    result = []
    for width in widths:
        group = [p[width] for p in pairs.values()]
        result.append({
            "width": width, "target_positions": width + 1,
            "paired_blocks": len(group),
            "median_verify_ms": 1000 * st.median(r["seconds"] for r in group),
            "median_cost_ratio_vs_ordinary": st.median(p[width]["seconds"] / p[0]["seconds"] for p in pairs.values()),
            "first_prediction_matches_stock": sum(r["first_prediction_matches_stock"] for r in group),
            "all_predictions_match_stock": sum(r["block_predictions_match_stock"] for r in group),
        })
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    rows = [json.loads(s) for s in (args.directory / "raw.jsonl").read_text().splitlines()]
    summary = summarize(rows)
    (args.directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Paired target verification shape costs", "",
             "Each block compares all widths from an identical prefix and cloned cache;",
             "the proposed tokens are teacher-forced stock continuation, not lookup drafts.",
             "Width 0 is an ordinary one-token target step; width k sends k+1 tokens to",
             "the target and materializes k+1 greedy predictions. Ratios are per-block",
             "cost ratios summarized by the median. They do not measure throughput or acceptance.", "",
             "| Proposed width | Target input positions | Paired blocks | Median step ms | Median cost / width-0 | First prediction = stock | Entire block = stock |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        n = r["paired_blocks"]
        lines.append(f"| {r['width']} | {r['target_positions']} | {n} | {r['median_verify_ms']:.2f} | {r['median_cost_ratio_vs_ordinary']:.3f}x | {r['first_prediction_matches_stock']}/{n} | {r['all_predictions_match_stock']}/{n} |")
    lines += ["", "Compare these paired costs with the observed acceptance counts in",
              "`results/analysis-v2/verification-costs.md`; multiplying aggregate medians",
              "across different prompt mixes would not be a valid counterfactual estimate."]
    (args.directory / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
