"""Build the README's editorial figures from the frozen V2 results.

Matplotlib is used only for documentation: python -m pip install matplotlib
Run: python scripts/plot_v2.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/v2/evaluation"
OUT = ROOT / "docs/figures"
INK = "#172b39"
MUTED = "#526779"
FAINT = "#d8e2e5"
BG = "#f8faf9"
TEAL = "#087f75"
ORANGE = "#d68b37"


def style() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": INK,
        "figure.facecolor": BG, "savefig.facecolor": BG,
        "svg.fonttype": "none",
    })


def canvas(title: str, subtitle: str, eyebrow: str, height: float = 5.3):
    fig = plt.figure(figsize=(12, height))
    fig.text(.055, .92, eyebrow.upper(), color=TEAL, weight="bold", fontsize=10)
    fig.text(.055, .82, title, color=INK, weight="bold", fontsize=21)
    fig.text(.055, .75, subtitle, color=MUTED, fontsize=11)
    return fig


def footer(fig, text: str) -> None:
    fig.text(.055, .055, text, fontsize=9, color=MUTED)


def save(fig, stem: str) -> None:
    for extension, options in (("svg", {}), ("png", {"dpi": 170})):
        fig.savefig(OUT / f"{stem}.{extension}", format=extension, **options)
    plt.close(fig)


def before_after(rows: list[dict], summary: dict) -> None:
    seconds = {mode: sum(float(r["median_seconds"]) for r in rows if r["mode"] == mode)
               for mode in ("stock", "fixed8")}
    tokens = {mode: sum(int(r["tokens"]) for r in rows if r["mode"] == mode)
              for mode in ("stock", "fixed8")}
    assert tokens["stock"] == tokens["fixed8"]
    fixed = next(m for m in summary["modes"] if m["mode"] == "fixed8")
    assert 0 < seconds["fixed8"] < seconds["stock"]
    reduction = 100 * (1 - seconds["fixed8"] / seconds["stock"])
    fig = canvas("The same output, in less time", f'FP32 · 12 evaluation prompts · {tokens["stock"]:,} generated tokens in each mode', "01 / End-to-end result")
    ax = fig.add_axes([.18, .23, .46, .39])
    ax.barh([1, 0], [seconds["stock"], seconds["fixed8"]], height=.43,
            color=["#8d9da7", TEAL], edgecolor="none")
    ax.set_xlim(0, 162)
    ax.set_ylim(-.6, 1.6)
    ax.set_yticks([])
    fig.text(.055, .514, "Stock MLX-LM", va="center", fontsize=12)
    fig.text(.055, .337, "Fixed-8 lookup", va="center", fontsize=12)
    ax.set_xticks([0, 50, 100, 150], ["0", "50", "100", "150 s"])
    ax.tick_params(axis="x", length=0, pad=9, labelsize=10)
    ax.grid(axis="x", color=FAINT, linewidth=1)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor(BG)
    for pos, mode in ((1, "stock"), (0, "fixed8")):
        ax.text(seconds[mode] + 2.5, pos, f'{seconds[mode]:.1f} s', va="center", weight="bold", color=INK, fontsize=12)

    card = FancyBboxPatch((.69, .26), .25, .39, transform=fig.transFigure,
                          boxstyle="round,pad=0.012,rounding_size=0.02", facecolor="#e6f4f0", edgecolor="none")
    fig.add_artist(card)
    fig.text(.715, .52, f"{reduction:.0f}%", fontsize=34, weight="bold", color=TEAL)
    fig.text(.715, .445, "less total time", fontsize=13, weight="bold")
    fig.text(.715, .355, "Exact FP32 token parity", fontsize=10, color=MUTED)
    fig.text(.715, .305, f'{fixed["parity_pass"]} / {fixed["runs"]} paired runs', fontsize=13, weight="bold", color=INK)
    footer(fig, "Times sum per-prompt medians across the 12 prompts; they are not one continuous benchmark run. Includes prefill.")
    save(fig, "v2-overview")


def workload(rows: list[dict]) -> None:
    by_id = defaultdict(dict)
    for r in rows:
        by_id[r["id"]][r["mode"]] = r
    labels = {
        "code_edit": "Code editing", "summarization": "Summarization",
        "extraction": "Extraction", "phase_open_first": "Open → copy",
        "phase_copy_first": "Copy → open", "open": "Open generation",
    }
    grouped = defaultdict(list)
    for prompt in by_id.values():
        row = prompt["fixed8"]
        grouped[row["category"]].append(prompt)
    data = []
    for category, prompts in grouped.items():
        stock = sum(float(p["stock"]["median_seconds"]) for p in prompts)
        fixed = sum(float(p["fixed8"]["median_seconds"]) for p in prompts)
        per_prompt = [float(p["fixed8"]["speedup"]) for p in prompts]
        data.append((category, stock / fixed, min(per_prompt), max(per_prompt)))
    data.sort(key=lambda x: -x[1])

    fig = canvas("Where lookup helps most",
                 "Fixed-8 versus stock · large dots: category aggregate · small dots: the two prompts",
                 "02 / Workload variation", height=5.8)
    ax = fig.add_axes([.23, .20, .66, .50])
    ax.axvline(1, ls=(0, (3, 3)), color="#8d9da7", lw=1.5)
    for i, (category, ratio, low, high) in enumerate(data):
        ax.plot([low, high], [i, i], lw=3, color="#b9d8d2", solid_capstyle="round")
        ax.scatter([low, high], [i, i], s=40, color="#b9d8d2", zorder=3)
        ax.scatter(ratio, i, s=145, color=TEAL, edgecolor=BG, linewidth=1.5, zorder=4)
        ax.text(ratio, i-.29, f"{ratio:.2f}×", ha="center", va="center", fontsize=11, weight="bold", color=TEAL)
    ax.set_xlim(.85, 5.12)
    ax.set_ylim(-.6, len(data) - .4)
    ax.invert_yaxis()
    ax.set_yticks(range(len(data)), [labels[d[0]] for d in data])
    ax.set_xticks([1, 2, 3, 4, 5], ["1×", "2×", "3×", "4×", "5×"])
    ax.tick_params(axis="y", length=0, pad=16, labelsize=12)
    ax.tick_params(axis="x", length=0, pad=9, labelsize=10)
    ax.grid(axis="x", color=FAINT)
    ax.set_axisbelow(True)
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_visible(False)
    footer(fig, "Category ratio = sum of stock median times / sum of fixed-8 median times. The 1× line means no change.")
    save(fig, "v2-prompts")


def adaptation(summary: dict) -> None:
    comp = summary["adaptive_fixed"]["all"]
    with (DATA / "phase_rounds.json").open() as fh:
        rounds = json.load(fh)
    phase = {name: {"accepted": 0, "drafted": 0, "cooldown": 0} for name in ("COPY", "ORIGINAL")}
    for row in rounds:
        if row["mode"] == "adaptive" and row["phase"] in phase:
            p = phase[row["phase"]]
            p["accepted"] += row["accepted"]
            p["drafted"] += row["drafted"]
            p["cooldown"] += row["cooldown_rounds"]
    fig = canvas("Adaptation is real; an advantage is not proven",
                 "Fewer proposals in low-reuse passages do not automatically reduce total latency",
                 "03 / Policy diagnosis", height=5.5)
    fig.text(.065, .645, "THROUGHPUT VS FIXED-8", fontsize=10, weight="bold", color=MUTED)
    ax = fig.add_axes([.065, .36, .44, .20])
    ax.axvline(1, ls=(0, (3, 3)), color="#8d9da7", lw=1.5)
    ax.plot([comp["low"], comp["high"]], [.5, .5], color=ORANGE, lw=7, solid_capstyle="round")
    ax.scatter(comp["ratio"], .5, s=160, color=ORANGE, edgecolor=BG, zorder=3)
    ax.set_xlim(.935, 1.025)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([.95, .975, 1, 1.025], ["0.950×", "0.975×", "1.000×", "1.025×"])
    ax.tick_params(axis="x", length=0, labelsize=9, pad=9)
    ax.grid(axis="x", color=FAINT)
    ax.set_axisbelow(True)
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.065, .275, f'{comp["ratio"]:.3f}×  ·  95% interval [{comp["low"]:.3f}, {comp["high"]:.3f}]', fontsize=13, weight="bold")

    fig.text(.60, .645, "PROPOSALS ACCEPTED BY SECTION", fontsize=10, weight="bold", color=MUTED)
    for y, name, color in ((.53, "COPY", TEAL), (.37, "ORIGINAL", ORANGE)):
        p = phase[name]
        pct = p["accepted"] / p["drafted"]
        fig.text(.60, y, name, fontsize=11, weight="bold", color=INK)
        fig.add_artist(FancyBboxPatch((.72, y-.002), .17, .025, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.009", facecolor=FAINT, edgecolor="none"))
        fig.add_artist(FancyBboxPatch((.72, y-.002), .17*pct, .025, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.009", facecolor=color, edgecolor="none"))
        fig.text(.91, y, f"{pct:.0%}", fontsize=12, weight="bold", color=color)
        fig.text(.72, y-.07, f'{p["accepted"]:,} / {p["drafted"]:,} tokens', fontsize=9, color=MUTED)
    fig.text(.60, .23, f'{phase["ORIGINAL"]["cooldown"]} cooldown rounds in ORIGINAL; none in COPY.', fontsize=10, color=MUTED)
    footer(fig, "Left: full request paired bootstrap. Right: post-hoc section diagnostics, not stock-relative speedups.")
    save(fig, "v2-policy")


def main() -> None:
    style()
    with (DATA / "summary.json").open() as fh:
        summary = json.load(fh)
    with (DATA / "per_prompt.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 48 and summary["total_blocks"] == 60
    before_after(rows, summary)
    workload(rows)
    adaptation(summary)
    print("Wrote three SVG and PNG figures to", OUT)


if __name__ == "__main__":
    main()
