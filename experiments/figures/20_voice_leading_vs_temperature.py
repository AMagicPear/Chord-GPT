"""Voice-leading smoothness vs sampling temperature.

The previous scripts measured AGGREGATE properties of the model's output
distribution (JSD, NLL). But what the listener actually hears is the
VOICE-LEADING QUALITY of the produced progression: how jumpy is each
chord-to-chord move?

This script computes, for each temperature T, the mean Tonnetz distance
between consecutive chord tokens in the model's generated progressions.
Lower = smoother voice leading (closer to GT's smooth 2.66). Higher =
more "jumpy" or dramatic progressions.

Combined with JSD (distribution match) and top-k accuracy (predictive
correctness), this gives three orthogonal axes:

  - JSD     : does the model sample with pop-music frequencies?
  - top-1   : does the model pick the right chord for this melody?
  - VLead   : are the model's chord-to-chord moves smooth?

Output:
    experiments/results/voice_leading_vs_temperature.png
    experiments/results/voice_leading_vs_temperature.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "results"


# ---- Tonnetz distance (mirrors src/tonnetz.py + paper voice_leading eval)
F_OFFSET_TO_ROOT = [0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5]
# For root offset r: F = (r*7) mod 12, then center to [-6, +6]
# C = r mod 3 - 1
def root_to_tonnetz(r: int) -> tuple[int, int]:
    f = (r * 7) % 12
    if f > 6:
        f -= 12
    c = (r % 3) - 1
    return f, c


# Pre-compute the 12x12 Tonnetz distance matrix (Euclidean over F-C)
TONNETZ_DIST = np.zeros((12, 12), dtype=np.float64)
for i in range(12):
    fi, ci = root_to_tonnetz(i)
    for j in range(12):
        fj, cj = root_to_tonnetz(j)
        TONNETZ_DIST[i, j] = np.sqrt((fi - fj) ** 2 + (ci - cj) ** 2)


def mean_voice_leading(counts: np.ndarray) -> float:
    """Mean Tonnetz distance per (non-zero) chord-pair transition.

    Includes both actual chord-changes AND same-chord repeats (where
    distance = 0). So this is "average smoothness of consecutive chord
    pairs as emitted by the model".
    """
    if counts.sum() == 0:
        return float("nan")
    total_d = 0.0
    n = 0
    for i in range(12):
        for j in range(12):
            c = int(counts[i, j])
            if c == 0:
                continue
            total_d += c * TONNETZ_DIST[i, j]
            n += c
    return total_d / n if n > 0 else float("nan")


def main() -> int:
    # ---- Load transition matrices from script 18 (temperature sweep) ----
    sweep = np.load(OUT_DIR / "chord_transition_temperature_data.npz")
    gt = sweep["ground_truth"]
    temps = sorted(float(k.replace("T_", "")) for k in sweep.files if k.startswith("T_"))

    # ---- Compute mean voice leading at each temperature ----
    gt_vl = mean_voice_leading(gt)
    print(f"Ground truth mean voice-leading distance: {gt_vl:.3f}")
    print()
    print(f"{'T':>5}  {'mean VL distance':>17}  {'vs GT':>10}")
    results = {"temperatures": temps, "mean_voice_leading": [],
               "gt_voice_leading": gt_vl}
    for T in temps:
        m = sweep[f"T_{T}"]
        vl = mean_voice_leading(m)
        results["mean_voice_leading"].append(vl)
        print(f"{T:>5.1f}  {vl:>17.3f}  {vl - gt_vl:>+10.3f}")

    # ---- Load JSD data from script 18 ----
    jsd_data = {}
    jsd_path = OUT_DIR / "chord_transition_temperature.json"
    if jsd_path.exists():
        j = json.loads(jsd_path.read_text())
        for T, jv in zip(j["temperatures"], j["jsd_vs_gt"]):
            jsd_data[T] = jv

    # ---- Plot: 3 panels side by side ----
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # Panel 1: Voice leading vs T (and GT line)
    ax = axes[0]
    ax.plot(temps, results["mean_voice_leading"], "-o", color="#1f77b4",
            lw=2, ms=8, label="Model-generated")
    ax.axhline(gt_vl, color="#d6604d", linestyle="--", lw=1.5,
               label=f"GT = {gt_vl:.2f}")
    ax.fill_between(temps, 0, results["mean_voice_leading"],
                    color="#1f77b4", alpha=0.10)
    ax.set_xlabel("Sampling temperature", fontsize=11)
    ax.set_ylabel("Mean Tonnetz distance per chord pair", fontsize=10)
    ax.set_title("Voice-leading smoothness\n"
                 "(lower = smoother, closer to GT's voice leading)",
                 fontsize=10, pad=8)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3, linestyle="--")
    # mark "best for voice leading"
    k_min = int(np.argmin(results["mean_voice_leading"]))
    ax.scatter([temps[k_min]], [results["mean_voice_leading"][k_min]],
               s=180, color="#1f77b4", marker="*", zorder=5, edgecolor="black")
    ax.annotate(f"smoothest at T = {temps[k_min]}",
                xy=(temps[k_min], results["mean_voice_leading"][k_min]),
                xytext=(temps[k_min] + 0.2, results["mean_voice_leading"][k_min] + 0.3),
                fontsize=9.5, fontweight="bold", color="#0b3d91",
                arrowprops=dict(arrowstyle="->", color="#0b3d91"))

    # Panel 2: JSD vs T
    ax = axes[1]
    if jsd_data:
        ts = sorted(jsd_data.keys())
        ax.plot(ts, [jsd_data[T] for T in ts], "-o", color="#9467bd",
                lw=2, ms=8)
        ax.set_xlabel("Sampling temperature", fontsize=11)
        ax.set_ylabel("JSD vs GT transition distribution", fontsize=10)
        ax.set_title("Distribution match (JSD)\n"
                     "(lower = transition matrix looks like pop music)",
                     fontsize=10, pad=8)
        ax.grid(alpha=0.3, linestyle="--")

    # Panel 3: VOICE LEADING vs JSD (Pareto plot)
    ax = axes[2]
    if jsd_data:
        ts = sorted(jsd_data.keys())
        vls = [results["mean_voice_leading"][temps.index(T)] for T in ts]
        jsds = [jsd_data[T] for T in ts]
        sc = ax.scatter(jsds, vls, s=80, c=ts, cmap="viridis",
                        edgecolor="black", lw=0.5)
        for T, j, v in zip(ts, jsds, vls):
            ax.annotate(f"{T:.1f}", (j, v),
                        xytext=(j + 0.02, v - 0.05), fontsize=9)
        # Add GT point for reference
        ax.scatter([0], [gt_vl], s=200, color="#d6604d", marker="*",
                   edgecolor="black", lw=1.5, label="GT", zorder=5)
        plt.colorbar(sc, ax=ax, label="temperature")
        ax.set_xlabel("JSD vs GT (distribution match)", fontsize=10)
        ax.set_ylabel("Mean voice-leading distance (smoothness)", fontsize=10)
        ax.set_title("Pareto view: distribution match vs smoothness\n"
                     "(no single T dominates both axes)",
                     fontsize=10, pad=8)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(alpha=0.3, linestyle="--")

    fig.suptitle(
        "Temperature trade-off:  low T → smooth but biased   ·   "
        "high T → matches GT but jumps around",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_png = OUT_DIR / "voice_leading_vs_temperature.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\n✓ Wrote: {out_png}")

    # Save JSON
    out_json = OUT_DIR / "voice_leading_vs_temperature.json"
    out_json.write_text(json.dumps({
        "gt_voice_leading": gt_vl,
        "temperatures": temps,
        "model_voice_leading": results["mean_voice_leading"],
        "model_jsd_vs_gt": [jsd_data.get(T, None) for T in temps],
    }, indent=2))
    print(f"✓ Wrote: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())