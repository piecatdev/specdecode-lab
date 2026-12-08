"""Compare exploratory BF16 verifier candidates and their break-even cost."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics as st


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze_run(rows, metadata):
    modes = metadata["modes"]
    ids = set(metadata["prompt_tokens"])
    repeats = metadata["repeats"]
    if metadata["dtype"] != "native" or repeats < 1:
        raise ValueError("Expected a native BF16 benchmark with repeats")
    index = {(r["id"], r["repeat"], r["mode"]): r for r in rows}
    expected = {(i, rep, mode) for i in ids for rep in range(repeats) for mode in modes}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("Incomplete, duplicate, or unexpected benchmark rows")
    result = {}
    for mode in modes:
        subset = [index[i, rep, mode] for i in sorted(ids) for rep in range(repeats)]
        base = [index[i, rep, "stock"] for i in sorted(ids) for rep in range(repeats)]
        parity = [r["tokens"] == b["tokens"] for r, b in zip(subset, base, strict=True)]
        traces = [t for r in subset for t in r["trace"]]
        full = [t for t in traces if t["drafted"] == 8]
        audited = [t for t in traces if t.get("shadow_audited")]
        result[mode] = {
            "parity": sum(parity), "runs": len(subset),
            "sum_prompt_median_seconds": sum(st.median(index[i, rep, mode]["seconds"] for rep in range(repeats)) for i in ids),
            "stock_ratio": st.median(index[i, rep, "stock"]["seconds"] / index[i, rep, mode]["seconds"] for i in ids for rep in range(repeats)),
            "width8_rounds": len(full),
            "width8_median_seconds": st.median(t["verify_seconds"] for t in full) if full else None,
            "width8_mean_emitted": sum(t["emitted"] for t in full) / len(full) if full else None,
            "audited": len(audited),
            "cache_disagreements": sum(t["shadow_cache_exact"] is False for t in audited),
            "cache_unavailable": sum(t["shadow_cache_exact"] is None for t in audited),
            "decision_disagreements": sum(t["shadow_first_decision_difference"] is not None for t in audited),
        }
    plain = result.get("plain")
    if plain and plain["width8_rounds"]:
        raise ValueError("Plain mode unexpectedly has width-8 rounds")
    ordinary = [t["verify_seconds"] for r in rows if r["mode"] == "plain" for t in r["trace"] if t["drafted"] == 0]
    result["ordinary_median_seconds"] = st.median(ordinary) if ordinary else None
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directories", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new report path")
    campaigns = []
    for directory in args.directories:
        metadata_path, raw_path = directory / "metadata.json", directory / "raw.jsonl"
        metadata = json.loads(metadata_path.read_text())
        rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
        campaigns.append((directory, metadata, analyze_run(rows, metadata), sha(metadata_path), sha(raw_path)))
    if len({(m["suite_sha256"], json.dumps(m["model"], sort_keys=True)) for _, m, _, _, _ in campaigns}) != 1:
        p.error("Runs use different suites or models")
    lines = ["# BF16 candidate campaign (exploratory)", "",
             "Single-repeat timings below are descriptive, not confidence intervals. Each row",
             "is compared only with stock in the same randomized paired run. Cache checks",
             "cover newly committed positions in audited blocks.", "",
             "| Run / mode | Token parity | Cache mismatches / audited | Sum of request times | Median paired stock speed ratio | Width-8 median cost | Width-8 mean emitted | Break-even cost |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    provenance = []
    for directory, _, report, meta_sha, raw_sha in campaigns:
        ordinary = report["ordinary_median_seconds"]
        for mode, value in report.items():
            if mode == "ordinary_median_seconds":
                continue
            width = value["width8_median_seconds"]
            emitted = value["width8_mean_emitted"]
            threshold = ordinary * emitted if ordinary is not None and emitted is not None else None
            audit = f'{value["cache_disagreements"]}/{value["audited"]}' if value["audited"] else "—"
            lines.append("| " + " | ".join((
                f"{directory.name} / {mode}", f'{value["parity"]}/{value["runs"]}', audit,
                f'{value["sum_prompt_median_seconds"]:.3f} s', f'{value["stock_ratio"]:.3f}×',
                f"{width*1000:.1f} ms" if width is not None else "—",
                f"{emitted:.2f}" if emitted is not None else "—",
                f"{threshold*1000:.1f} ms" if threshold is not None else "—",
            )) + " |")
        provenance.append(f"- `{directory}`: metadata SHA-256 `{meta_sha}`, raw SHA-256 `{raw_sha}`.")
    lines += ["", "## Provenance", "", *provenance, "",
              "Break-even cost = observed mean emitted tokens in width-8 rounds × median ordinary",
              "target-step cost in that run. It is a rough per-round target, not a predicted",
              "request speedup: prefill, lookup misses, rejection mix and host variation remain.", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(args.output)


if __name__ == "__main__":
    main()
