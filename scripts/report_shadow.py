"""Summarize serial-shadow parity, cache divergence, and wall time."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics as st


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"]].append(row)
    if "stock" not in groups or not any(m.endswith("_shadow") for m in groups):
        raise ValueError("Expected stock and at least one shadow mode")
    ids = {r["id"] for r in groups["stock"]}
    pairs = {(r["id"], r.get("repeat", 0)) for r in groups["stock"]}
    report = {}
    modes = ["stock", *sorted(set(groups) - {"stock"})]
    for mode in modes:
        group = groups[mode]
        if len(group) != len(pairs) or {(r["id"], r.get("repeat", 0)) for r in group} != pairs:
            raise ValueError(f"Incomplete prompt coverage for {mode}")
        report[mode] = {
            "runs": len(group),
            "parity_pass": sum(r["token_parity"] for r in group),
            "sum_prompt_median_seconds": sum(st.median(r["seconds"] for r in group if r["id"] == i) for i in ids),
        }
    for mode in modes:
        if not mode.endswith("_shadow"):
            continue
        traces = [t for r in groups[mode] for t in r["trace"] if t.get("shadow_audited")]
        report[mode + "_diagnostics"] = {
            "audited_blocks": len(traces),
            "block_decision_disagreements": sum(t["shadow_first_decision_difference"] is not None for t in traces),
            "block_cache_disagreements": sum(t["shadow_cache_exact"] is False for t in traces),
            "block_cache_unavailable": sum(t["shadow_cache_exact"] is None for t in traces),
            "max_observed_cache_abs_difference": max((t["shadow_cache_max_abs"] for t in traces if t["shadow_cache_max_abs"] is not None), default=None),
        }
    if "fixed8_shadow" in groups:
        report["shadow_diagnostics"] = report["fixed8_shadow_diagnostics"]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = [json.loads(s) for s in (args.directory / "raw.jsonl").read_text().splitlines()]
    result = summarize(rows)
    (args.directory / "shadow-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    modes = list(dict.fromkeys(r["mode"] for r in rows))
    lines = ["# Serial-shadow diagnostic", "",
             "The shadow mode keeps the serial branch's tokens and cache. It executes",
             "the block branch only for comparison, so its timing is an overhead control,",
             "not a proposed acceleration. Parity below is relative to same-precision stock.", "",
             "| Mode | Parity / runs | Sum of per-prompt median seconds |",
             "|---|---:|---:|"]
    for mode in modes:
        row = result[mode]
        lines.append(f"| {mode} | {row['parity_pass']}/{row['runs']} | {row['sum_prompt_median_seconds']:.3f} |")
    for mode in modes:
        if mode + "_diagnostics" not in result:
            continue
        d = result[mode + "_diagnostics"]
        lines += ["", f"## {mode}", "", f"Audited proposed blocks: **{d['audited_blocks']}**.",
              f"Block-versus-serial decision disagreements: **{d['block_decision_disagreements']}**.",
              f"Block-versus-serial committed-cache disagreements: **{d['block_cache_disagreements']}**",
              f"(comparison unavailable in {d['block_cache_unavailable']} blocks).",
              f"Largest observed absolute K/V difference: **{d['max_observed_cache_abs_difference']}**."]
    lines += ["", "A matching token sequence does not imply matching cache state. The cache",
              "comparison covers newly committed K/V positions at audited rounds."]
    (args.directory / "shadow-summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
