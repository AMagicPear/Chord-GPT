"""Plot training-loss curves comparing Tonnetz vs absolute-pitch baseline.

Reads the per-step JSONL training logs (downloaded from l-machine after
training) and produces a publication-quality comparison figure with three
panels:

    1. Validation loss (the headline number from the README)
    2. Training loss (same data, same x-axis)
    3. Per-step gap = absolute - tonnetz val loss (the "advantage" curve)

Output:
    experiments/results/loss_curves.png       (300 DPI, publication-quality)
    experiments/results/loss_curves.svg       (vector, for slide/video overlay)
    experiments/results/loss_data.csv         (parsed tidy data, for the slide)

Run:
    python experiments/scripts/10_plot_loss_curves.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---- Paths ----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "experiments" / "raw_logs"
OUT = ROOT / "experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

TONNETZ_LOG = LOGS / "train_log_tonnetz.jsonl"
ABS_LOG = LOGS / "train_log_absolute.jsonl"


# ---- Load -----------------------------------------------------------------
def load(path: Path) -> list[dict]:
    """Read a JSONL training log into a list of dicts."""
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


tonnetz = load(TONNETZ_LOG)
absolute = load(ABS_LOG)

t_steps = [e["step"] for e in tonnetz]
t_train = [e["train_loss"] for e in tonnetz]
t_val = [e["val_loss"] for e in tonnetz]

a_steps = [e["step"] for e in absolute]
a_train = [e["train_loss"] for e in absolute]
a_val = [e["val_loss"] for e in absolute]

t_best = min(tonnetz, key=lambda e: e["val_loss"])
a_best = min(absolute, key=lambda e: e["val_loss"])

print(f"Tonnetz  : {len(tonnetz):>3} samples, best val={t_best['val_loss']:.4f} @ step {t_best['step']}")
print(f"Absolute : {len(absolute):>3} samples, best val={a_best['val_loss']:.4f} @ step {a_best['step']}")
print(f"Gap at best step: {a_best['val_loss'] - t_best['val_loss']:+.4f}")


# ---- Style ----------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

COL_T = "#1f77b4"   # Tonnetz  — blue
COL_A = "#d6604d"   # Absolute — warm red
COL_GAP = "#7f7f7f"


# ---- Figure ---------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(
    3, 1, figsize=(9, 8), sharex=True,
    gridspec_kw={"height_ratios": [3, 2, 1.6]},
)

# Panel 1 — validation loss (the headline)
ax1.plot(t_steps, t_val, "-o", color=COL_T, lw=2, ms=5,
         label=f"Tonnetz (best {t_best['val_loss']:.4f} @ step {t_best['step']})")
ax1.plot(a_steps, a_val, "-o", color=COL_A, lw=2, ms=5,
         label=f"Absolute (best {a_best['val_loss']:.4f} @ step {a_best['step']})")

ax1.scatter([t_best["step"]], [t_best["val_loss"]], s=140,
            marker="*", color=COL_T, edgecolor="black", zorder=5)
ax1.scatter([a_best["step"]], [a_best["val_loss"]], s=140,
            marker="*", color=COL_A, edgecolor="black", zorder=5)

# Shade the gap between the two curves
ax1.fill_between(t_steps, t_val, a_val, color=COL_GAP, alpha=0.12,
                 label="Tonnetz advantage region")

ax1.annotate(
    f"Δ = {a_best['val_loss'] - t_best['val_loss']:.4f}\n"
    f"({(a_best['val_loss'] - t_best['val_loss']) / a_best['val_loss'] * 100:+.1f}%)",
    xy=(t_best["step"], t_best["val_loss"]),
    xytext=(t_best["step"] + 1200, t_best["val_loss"] + 0.16),
    fontsize=10, fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
    bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=COL_GAP),
)

ax1.set_ylabel("Validation loss")
ax1.set_title(
    "Chord-GPT training: Tonnetz vs absolute-pitch baseline\n"
    "(4-layer · 4-head · 128-dim · ~1M params · 20 969 songs)",
    fontsize=12, fontweight="bold", pad=12,
)
ax1.legend(loc="upper right", framealpha=0.92, fontsize=9)
ax1.set_ylim(0.20, 0.85)


# Panel 2 — training loss (sanity check that we are not under-fit)
ax2.plot(t_steps, t_train, "-o", color=COL_T, lw=2, ms=5, label="Tonnetz")
ax2.plot(a_steps, a_train, "-o", color=COL_A, lw=2, ms=5, label="Absolute")
ax2.set_ylabel("Training loss")
ax2.legend(loc="upper right", framealpha=0.92, fontsize=9)
ax2.set_ylim(0.20, 0.85)


# Panel 3 — gap (absolute - tonnetz) per step
gap = [a - t for a, t in zip(a_val, t_val)]
gap_steps = t_steps  # same eval grid
ax3.plot(gap_steps, gap, "-o", color=COL_GAP, lw=2, ms=5)
ax3.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
ax3.fill_between(gap_steps, 0, gap, color=COL_GAP, alpha=0.18)
ax3.set_ylabel("Gap (Abs − Tonnetz)")
ax3.set_xlabel("Training step")
ax3.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

# Final-step annotation
ax3.annotate(
    f"final gap = {gap[-1]:+.4f}",
    xy=(gap_steps[-1], gap[-1]),
    xytext=(gap_steps[-1] - 2200, gap[-1] + 0.02),
    fontsize=9, ha="right",
    arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
)


# ---- Save -----------------------------------------------------------------
png = OUT / "loss_curves.png"
svg = OUT / "loss_curves.svg"
csv_out = OUT / "loss_data.csv"

fig.tight_layout()
fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(svg, bbox_inches="tight")

with csv_out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "tonnetz_train", "tonnetz_val", "absolute_train", "absolute_val", "gap_val"])
    for ts, tt, tv, at, av in zip(t_steps, t_train, t_val, a_train, a_val):
        # zip implicitly pairs t_step with its own train/val; a_train/a_val
        # walk the absolute timeline which is on the same step grid.
        abs_v = next(a["val_loss"] for a in absolute if a["step"] == ts)
        w.writerow([ts, f"{tt:.6f}", f"{tv:.6f}", f"{at:.6f}", f"{abs_v:.6f}", f"{abs_v - tv:+.6f}"])

print(f"\n✓ Wrote: {png.relative_to(ROOT)}")
print(f"✓ Wrote: {svg.relative_to(ROOT)}")
print(f"✓ Wrote: {csv_out.relative_to(ROOT)}")