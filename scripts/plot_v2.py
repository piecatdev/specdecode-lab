"""Render three README figures from frozen FP32 and native-BF16 artifacts.

Documentation-only dependency: Matplotlib. No MLX import, model load, or GPU.
Run from the repository root: python scripts/plot_v2.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FP32 = ROOT / "results/v2/evaluation"
BF16 = ROOT / "results/bf16-diagnostics/bf16-holdout-01"
BF16_INSPECTED = ROOT / "results/bf16-diagnostics/metal-mlp-repeat-02/raw.jsonl"
BF16_SNAPSHOT = ROOT / "results/figure-data/bf16-holdout.json"
OUT = ROOT / "docs/figures"
INK = "#172b39"
SECONDARY = "#405565"
GRID = "#d8e2e8"
WHITE = "#ffffff"
TEAL = "#007d74"  # Fixed-8 FP32 and favorable BF16 workload
RUST = "#aa512c"  # Regressing BF16 workload
BLUE = "#275c92"  # BF16 holdout estimate
GREY = "#708390"  # Individual prompts and neutral categories


def configure() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": SECONDARY,
        "xtick.color": SECONDARY,
        "ytick.color": INK,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "svg.fonttype": "none",
        "svg.hashsalt": "specdecode-readme-figures-v3",
        "axes.unicode_minus": False,
    })


def header(fig, number: str, title: str, subtitle: str) -> None:
    fig.text(.055, .965, number, color=TEAL, weight="bold", fontsize=10, va="top")
    fig.text(.055, .913, title, weight="bold", fontsize=19, va="top")
    fig.text(.055, .843, subtitle, color=SECONDARY, fontsize=11, va="top")


def axes_style(ax, ticks: list[float]) -> None:
    ax.set_xticks(ticks, [f"{v:g}×" for v in ticks])
    ax.tick_params(axis="both", length=0, pad=9)
    ax.grid(axis="x", color=GRID, lw=.9, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(1, color=SECONDARY, lw=1.5, ls=(0, (4, 3)), zorder=1)


def save(fig, stem: str) -> None:
    for extension, options in (("svg", {"metadata": {"Date": None}}),
                               ("png", {"dpi": 180})):
        path = OUT / f"{stem}.{extension}"
        fig.savefig(path, format=extension, **options)
        if extension == "svg":
            # Matplotlib leaves spaces before newlines inside multiline path data.
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def load_fp32() -> tuple[dict, list[dict]]:
    summary = json.loads((FP32 / "summary.json").read_text())
    with (FP32 / "per_prompt.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert summary["total_blocks"] == 60 and summary["clean_blocks"] == 47
    assert len(rows) == 48 and len({r["id"] for r in rows}) == 12
    assert all(r["parity"] == "True" for r in rows)
    assert all(m["parity_pass"] == m["runs"] == 60 for m in summary["modes"])
    raw = [json.loads(line) for line in (FP32 / "raw.jsonl").read_text().splitlines()]
    assert len(raw) == 240
    summary["_length_caps"] = sum(r["stop"] == "length" for r in raw if r["mode"] == "fixed8")
    return summary, rows


def fp32_workloads(summary: dict, rows: list[dict]) -> None:
    prompts = defaultdict(dict)
    for row in rows:
        prompts[row["id"]][row["mode"]] = row
    labels = {
        "code_edit": "Code editing", "summarization": "Summarization",
        "extraction": "Extraction", "phase_open_first": "Open → copy",
        "phase_copy_first": "Copy → open", "open": "Open generation",
    }
    grouped = defaultdict(list)
    for prompt in prompts.values():
        grouped[prompt["fixed8"]["category"]].append(prompt)
    assert set(grouped) == set(labels) and all(len(group) == 2 for group in grouped.values())
    series = []
    for category, group in grouped.items():
        stock = sum(float(p["stock"]["median_seconds"]) for p in group)
        fixed = sum(float(p["fixed8"]["median_seconds"]) for p in group)
        individual = sorted(float(p["fixed8"]["speedup"]) for p in group)
        series.append((category, stock / fixed, individual))
    series.sort(key=lambda item: -item[1])
    fixed_mode = next(m for m in summary["modes"] if m["mode"] == "fixed8")

    fig = plt.figure(figsize=(9.6, 6.05))
    header(fig, "01  /  FP32 WORKLOADS", "Lookup pays when text can be reused",
           "Fixed-8 / stock full-request throughput · 12 held-out prompts, 5 repeats each")
    fig.text(.055, .769, f"Overall  {fixed_mode['ratio']:.3f}×", color=TEAL, weight="bold", fontsize=15)
    fig.text(.328, .774, "60/60 observed token prefixes match stock", color=SECONDARY, fontsize=10)
    fig.text(.94, .749, "CATEGORY RATIO", ha="right", color=TEAL, fontsize=9, weight="bold")
    ax = fig.add_axes([.245, .185, .67, .54])
    ax.set_xlim(.83, 5.18)
    ax.set_ylim(len(series) - .45, -.55)
    axes_style(ax, [1, 2, 3, 4, 5])
    ax.set_yticks(range(len(series)), [labels[c] for c, _, _ in series])
    ax.tick_params(axis="y", labelsize=11, pad=12)
    for i, (_, ratio, individual) in enumerate(series):
        lo, hi = individual
        ax.plot([lo, hi], [i, i], color="#a8c7c3", lw=2, zorder=2)
        ax.scatter(individual, [i, i], s=49, facecolor=WHITE,
                   edgecolor=GREY, linewidth=1.4, zorder=3)
        ax.scatter(ratio, i, s=145, facecolor=TEAL, edgecolor=WHITE,
                   linewidth=1.5, zorder=4)
        # A fixed right column keeps close ratios at 1× legible.
        ax.text(5.15, i, f"{ratio:.2f}×", color=TEAL, weight="bold",
                ha="right", va="center", fontsize=11)
    fig.text(.055, .104, "Filled dot: summed prompt-median time ratio. Hollow dots: each prompt. 1× = equal stock throughput.",
             color=SECONDARY, fontsize=9)
    fig.text(.055, .061, f"All {summary['total_blocks']} pairs include {summary['total_blocks'] - summary['clean_blocks']} flagged blocks; "
             f"{summary['_length_caps']}/{summary['total_blocks']} runs per method end at the length cap.",
             color=SECONDARY, fontsize=9)
    save(fig, "fp32-workloads")


def fp32_controller(summary: dict) -> None:
    comparison = summary["adaptive_fixed"]["all"]
    assert comparison["paired_runs"] == summary["total_blocks"]
    fig = plt.figure(figsize=(9.6, 3.65))
    header(fig, "02  /  FP32 CONTROLLER", "Adaptation did not beat fixed-8",
           "Paired full-request throughput · adaptive / fixed-8 · 12 prompts × 5 repeats")
    ax = fig.add_axes([.11, .33, .77, .35])
    ax.set_xlim(.94, 1.025)
    ax.set_ylim(0, 1)
    axes_style(ax, [.95, .975, 1, 1.025])
    ax.set_yticks([])
    ax.plot([comparison["low"], comparison["high"]], [.52, .52],
            color=RUST, lw=5, solid_capstyle="round", zorder=3)
    ax.scatter(comparison["ratio"], .52, s=175, color=RUST,
               edgecolor=WHITE, linewidth=1.5, zorder=4)
    fig.text(.11, .17, f"{comparison['ratio']:.3f}×", color=RUST, weight="bold", fontsize=17)
    fig.text(.29, .177, f"95% paired hierarchical bootstrap interval  [{comparison['low']:.3f}, {comparison['high']:.3f}]",
             color=INK, fontsize=11)
    fig.text(.055, .065, f"All {summary['total_blocks']} pairs, including "
             f"{summary['total_blocks'] - summary['clean_blocks']} flagged blocks. "
             "Interval crosses 1×; superiority is not established.",
             color=SECONDARY, fontsize=9)
    save(fig, "fp32-controller")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_bf16_data() -> None:
    """Reduce existing GPU logs to the plot's inputs; preserve source hashes."""
    lock = json.loads((ROOT / "benchmarks/bf16-holdout-01.lock.json").read_text())
    metadata_path, audit_path, raw_path = (BF16 / name for name in
                                           ("metadata.json", "audit.json", "raw.jsonl"))
    metadata = json.loads(metadata_path.read_text())
    audit = json.loads(audit_path.read_text())
    ids = set(lock["holdout_ids"])
    original_rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
    included_modes = ("stock", "fixed8_wavefront", "fixed8_wavefront_shadow")
    rows = []
    for row in original_rows:
        if row["id"] not in ids or row["mode"] not in included_modes:
            continue
        compact = {key: row[key] for key in ("id", "category", "repeat", "mode", "seconds",
                                             "token_parity", "stop")}
        if row["mode"] == "fixed8_wavefront_shadow":
            compact["checks"] = [
                {key: round_[key] for key in ("shadow_cache_exact", "shadow_first_decision_difference")}
                for round_ in row["trace"] if round_.get("shadow_audited")
            ]
        rows.append(compact)
    old_ids = {row["id"] for line in (ROOT / "benchmarks/prompts-before-holdout.jsonl").read_text().splitlines()
               if (row := json.loads(line))["split"] == "evaluation"}
    inspected = [{key: row[key] for key in ("id", "repeat", "mode", "seconds")}
                 for line in BF16_INSPECTED.read_text().splitlines()
                 if (row := json.loads(line))["id"] in old_ids and
                 row["mode"] in ("stock", "fixed8_wavefront")]
    snapshot = {
        "original_sha256": {"metadata": digest(metadata_path), "audit": digest(audit_path),
                            "raw": digest(raw_path), "inspected_raw": digest(BF16_INSPECTED)},
        "metadata": {key: metadata[key] for key in ("suite_sha256", "sources_sha256",
                                                    "dtype", "repeats", "max_tokens")},
        "audit": audit, "rows": rows, "inspected_rows": inspected,
    }
    BF16_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    BF16_SNAPSHOT.write_text(json.dumps(snapshot, sort_keys=True, indent=2) + "\n")


def load_bf16() -> tuple[dict, list[dict], dict, list[dict]]:
    lock = json.loads((ROOT / "benchmarks/bf16-holdout-01.lock.json").read_text())
    snapshot = json.loads(BF16_SNAPSHOT.read_text())
    metadata, audit = snapshot["metadata"], snapshot["audit"]
    for key, path in (("metadata", BF16 / "metadata.json"), ("audit", BF16 / "audit.json"),
                      ("raw", BF16 / "raw.jsonl"), ("inspected_raw", BF16_INSPECTED)):
        if path.exists():
            assert digest(path) == snapshot["original_sha256"][key], f"Changed source artifact: {path}"
    assert digest(ROOT / "benchmarks/bf16-holdout-01.jsonl") == lock["holdout_sha256"]
    assert digest(ROOT / "benchmarks/prompts.jsonl") == lock["combined_suite_sha256"]
    assert metadata["suite_sha256"] == lock["combined_suite_sha256"]
    assert all(metadata["sources_sha256"].get(name) == sha for name, sha in lock["source_sha256"].items())
    assert metadata["dtype"] == "native" and metadata["repeats"] == lock["run"]["repeats"]
    assert metadata["max_tokens"] == lock["run"]["max_tokens"]
    assert audit["complete"] and audit["source_hashes_match"]
    rows = snapshot["rows"]
    assert audit["rows"] == 264
    ids = set(lock["holdout_ids"])
    holdout = [row for row in rows if row["id"] in ids]
    included_modes = ("stock", "fixed8_wavefront", "fixed8_wavefront_shadow")
    assert len(holdout) == len(ids) * lock["run"]["repeats"] * len(included_modes)
    assert all(Counter(r["mode"] for r in holdout if r["id"] == id_ and r["repeat"] == rep)
               == Counter(included_modes)
               for id_ in ids for rep in range(lock["run"]["repeats"]))
    return lock, holdout, audit, snapshot["inspected_rows"]


def prompt_bootstrap(rows: list[dict], ids: list[str], seed: int) -> tuple[float, float]:
    # Keep both repeats of a prompt together; never treat them as independent prompts.
    paired = defaultdict(dict)
    for row in rows:
        if row["mode"] in ("stock", "fixed8_wavefront"):
            paired[row["id"]][row["repeat"], row["mode"]] = row["seconds"]
    values = {id_: (sum(paired[id_][rep, "stock"] for rep in (0, 1)),
                    sum(paired[id_][rep, "fixed8_wavefront"] for rep in (0, 1)))
              for id_ in ids}
    rng = random.Random(seed)
    draws = []
    for _ in range(20_000):
        sample = [values[rng.choice(ids)] for _ in ids]
        draws.append(sum(x for x, _ in sample) / sum(y for _, y in sample))
    draws.sort()
    return draws[int(.025 * len(draws))], draws[int(.975 * len(draws))]


def inspected_ratios(rows: list[dict]) -> list[float]:
    """Historical context from a separate run, never combined with holdout rows."""
    ratios = []
    for rep in (0, 1):
        stock = sum(r["seconds"] for r in rows if r["repeat"] == rep and r["mode"] == "stock")
        candidate = sum(r["seconds"] for r in rows if r["repeat"] == rep and
                        r["mode"] == "fixed8_wavefront")
        assert stock > 0 and candidate > 0
        ratios.append(stock / candidate)
    return ratios


def bf16_holdout(lock: dict, rows: list[dict], audit: dict, inspected: list[dict]) -> None:
    ids = sorted(lock["holdout_ids"])
    mode_rows = {mode: [r for r in rows if r["mode"] == mode] for mode in lock["run"]["modes"]}
    candidate = mode_rows["fixed8_wavefront"]
    shadow = mode_rows["fixed8_wavefront_shadow"]
    assert len(candidate) == len(ids) * 2 and all(r["token_parity"] for r in candidate)
    stops = Counter(r["stop"] for r in candidate)
    assert stops["eos"] + stops["length"] == len(candidate)
    checks = [round_ for row in shadow for round_ in row["checks"]]
    assert checks and all(r.get("shadow_cache_exact") is True and
                          r.get("shadow_first_decision_difference") is None for r in checks)
    assert all(id_.startswith("holdout_") for id_ in ids)
    stock_total = sum(r["seconds"] for r in mode_rows["stock"])
    candidate_total = sum(r["seconds"] for r in candidate)
    overall = stock_total / candidate_total
    low, high = prompt_bootstrap(rows, ids, lock["run"]["seed"])
    categories = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row)
    ratios = {category: sum(r["seconds"] for r in group if r["mode"] == "stock") /
                          sum(r["seconds"] for r in group if r["mode"] == "fixed8_wavefront")
              for category, group in categories.items()}
    counts = Counter(r["category"] for r in mode_rows["stock"])
    labels = {"copy": "Copy", "extraction": "Extraction", "code_edit": "Code edit",
              "open": "Open", "reasoning": "Reasoning", "summary": "Summary",
              "translation": "Translation"}
    assert set(ratios) == set(labels)
    ordered = sorted(ratios, key=lambda category: -ratios[category])

    fig = plt.figure(figsize=(9.6, 6.65))
    header(fig, "03  /  NATIVE BF16 HOLDOUT", "Parity holds; speed depends on workload",
           "Stock / Metal verifier full-request time · 12 new prompts × 2 repeats")
    fig.text(.055, .787, f"{len(candidate)}/{len(candidate)} observed sequences match", color=BLUE,
             weight="bold", fontsize=13)
    fig.text(.52, .787, f"0/{len(checks)} audited K/V differences", color=BLUE,
             weight="bold", fontsize=13)
    fig.text(.055, .751, f"{stops['eos']} reach EOS; {stops['length']} stop at the "
             f"{lock['run']['max_tokens']}-token generation cap.", color=SECONDARY, fontsize=9)
    ax = fig.add_axes([.245, .215, .67, .48])
    ax.set_xlim(.55, 2.32)
    ax.set_ylim(-.65, 7.65)
    axes_style(ax, [.75, 1, 1.25, 1.5, 2])
    ax.set_yticks([7] + list(range(6, -1, -1)),
                  ["All holdout"] + [f"{labels[category]} ({counts[category] // 2})"
                                     for category in ordered])
    ax.tick_params(axis="y", labelsize=11, pad=12)
    ax.plot([low, high], [7, 7], color=BLUE, lw=5, solid_capstyle="round", zorder=3)
    ax.scatter(overall, 7, s=175, color=BLUE, edgecolor=WHITE, linewidth=1.5, zorder=4)
    ax.text(high + .045, 7, f"{overall:.3f}×  [{low:.3f}, {high:.3f}]",
            color=BLUE, fontsize=10, weight="bold", va="center")
    for y, category in zip(range(6, -1, -1), ordered, strict=True):
        value = ratios[category]
        color = TEAL if value >= 1 else RUST
        ax.scatter(value, y, s=94, facecolor=color, edgecolor=WHITE,
                   linewidth=1.3, zorder=3)
        left = .89 < value < 1
        ax.text(value - .045 if left else value + .045, y, f"{value:.3f}×",
                ha="right" if left else "left", color=color,
                weight="bold", fontsize=10, va="center")
    fig.text(.055, .101, "1× = equal BF16 stock time. Interval: 20,000 prompt-cluster draws; repeats stay together.",
             color=SECONDARY, fontsize=9)
    previous = inspected_ratios(inspected)
    if previous:
        fig.text(.055, .062,
                 f"Earlier inspected prompts: {min(previous):.3f}–{max(previous):.3f}× in separate runs. "
                 "Not pooled with this holdout.", color=SECONDARY, fontsize=9)
    save(fig, "bf16-holdout")
    print(f"BF16 holdout: {overall:.3f}× [{low:.3f}, {high:.3f}]; "
          f"{len(candidate)}/{len(candidate)} observed sequences "
          f"({stops['eos']} EOS, {stops['length']} capped); 0/{len(checks)} K/V differences; "
          f"artifact parity failures={audit['parity_failures']} (other modes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-data", action="store_true",
                        help="rebuild the compact BF16 figure artifact from local original GPU logs")
    args = parser.parse_args()
    if args.refresh_data:
        freeze_bf16_data()
    configure()
    summary, fp32_rows = load_fp32()
    lock, bf16_rows, audit, inspected = load_bf16()
    fp32_workloads(summary, fp32_rows)
    fp32_controller(summary)
    bf16_holdout(lock, bf16_rows, audit, inspected)
    print("Wrote three SVG and PNG figures to", OUT)


if __name__ == "__main__":
    main()
