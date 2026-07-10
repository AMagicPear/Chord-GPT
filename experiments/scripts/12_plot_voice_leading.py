"""Voice-leading comparison plot for the Chord-GPT video.

The voice_leading_tonnetz.json file holds aggregate statistics — mean,
median, quartiles — for ground-truth vs model-generated chord pairs.
We don't have the raw per-pair distances, so the most honest visualisation
is a "summary indicator" plot (mean ± IQR) per metric, side by side.

The headline result: model-generated chord-change pairs have mean Tonnetz
distance 2.66, ground truth has 2.73 — the model is doing genuine voice
leading, not random jumps.

Output:
    experiments/results/voice_leading_comparison.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "experiments" / "results" / "voice_leading_tonnetz.json"
OUT = ROOT / "experiments" / "results" / "voice_leading_comparison.png"

data = json.loads(SRC.read_text())
gt = data["ground_truth"]
mg = data["model_generated"]


def summarise(d):
    """Extract (mean, p25, p75) from a percentile dict, or wrap a scalar."""
    if isinstance(d, dict):
        return {"mean": d["mean"], "p25": d["p25"], "p75": d["p75"]}
    # scalar (e.g. fraction_same_quality) — no IQR available
    return {"mean": float(d), "p25": float(d), "p75": float(d)}


# The four most informative comparisons — chord-to-chord distance only
# (we drop "all_pairs" because 92% of frames are no-change and the median=0
#  dominates the visual).
metrics = [
    ("change_pairs_tonnetz",
     "Chord-change distance\n(Tonnetz units)", 4.0),
    ("change_pairs_semitone",
     "Chord-change distance\n(semitone units)", 5.0),
    ("fraction_same_quality",
     "Same-quality\nratio", 1.0),
    ("fraction_same_position",
     "Same-position\nratio", 1.0),
]

# Style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})
COL_GT = "#1f77b4"   # blue
COL_MG = "#d6604d"   # warm red


fig, axes = plt.subplots(1, 4, figsize=(14, 4.5))
fig.suptitle(
    "Model-generated chord changes ≈ ground-truth chord changes\n"
    "(400 test songs, free generation, temperature = 1.0)",
    fontsize=13, fontweight="bold", y=1.02,
)

for ax, (key, title, ylim) in zip(axes, metrics):
    s_gt = summarise(gt[key])
    s_mg = summarise(mg[key])

    # Plot: bar for mean + error bar for IQR + connecting line for delta
    x_pos = [0, 1]
    means = [s_gt["mean"], s_mg["mean"]]
    p25 = [s_gt["p25"], s_mg["p25"]]
    p75 = [s_gt["p75"], s_mg["p75"]]
    # Error bar convention: distance from bar to upper/lower point
    err_lo = [m - lo for m, lo in zip(means, p25)]
    err_hi = [hi - m for m, hi in zip(means, p75)]

    colors = [COL_GT, COL_MG]
    bars = ax.bar(
        x_pos, means, yerr=[err_lo, err_hi],
        color=colors, edgecolor="black", linewidth=0.8,
        capsize=8, error_kw=dict(lw=1.2), width=0.55, alpha=0.9,
    )

    # Value labels above each bar
    for i, m in enumerate(means):
        suffix = "" if key.startswith("fraction") else ""
        ax.text(i, m + (err_hi[i] if i == 1 else 0) + ylim * 0.02,
                f"{m:.3f}", ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Ground\ntruth", "Model\ngenerated"], fontsize=10)
    ax.set_title(title, fontsize=10.5, pad=8)
    ax.set_ylim(0, ylim)

    # Headline delta annotation
    delta = means[1] - means[0]
    pct = delta / means[0] * 100 if means[0] != 0 else 0
    if key.startswith("fraction"):
        # For ratios, lower is "different", higher is "same" — both close to 1 = good
        ax.text(0.5, ylim * 0.92,
                f"Δ = {delta:+.3f}\n({pct:+.1f}%)",
                ha="center", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="#fffacd", edgecolor="#888"),
                transform=ax.transData)
    else:
        ax.text(0.5, ylim * 0.92,
                f"|Δ| = {abs(delta):.3f}\n({pct:+.1f}%)",
                ha="center", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="#fffacd", edgecolor="#888"),
                transform=ax.transData)

fig.tight_layout()
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print(f"✓ Wrote: {OUT}")

# Print headline numbers
print("\n=== Headline comparison ===")
print(f"  Tonnetz chord-change distance:")
print(f"    ground truth mean = {gt['change_pairs_tonnetz']['mean']:.3f}")
print(f"    model mean        = {mg['change_pairs_tonnetz']['mean']:.3f}")
print(f"    Δ                 = {mg['change_pairs_tonnetz']['mean'] - gt['change_pairs_tonnetz']['mean']:+.3f}")
print(f"  Same-quality ratio:")
print(f"    ground truth      = {gt['fraction_same_quality']:.3f}")
print(f"    model             = {mg['fraction_same_quality']:.3f}")