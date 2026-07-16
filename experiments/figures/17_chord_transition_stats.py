"""Statistical analysis of chord transition matrices.

Three questions, three answers:

  1. How confident are we in the per-cell P(target|source) estimates from
     the model?  → bootstrap 95% CIs from the existing 1,403 transitions.

  2. Is the model's overall transition distribution different from GT's?
     → KL divergence, Jensen-Shannon divergence.

  3. Could the observed divergence be just sampling noise?  → GT
     self-consistency baseline: split GT in half, compare halves. This is
     the noise floor for "same underlying distribution".

Also reports a uniform-distribution baseline as the "zero skill" reference.

Output:
    experiments/results/chord_transition_stats.png  (3-panel plot)
    experiments/results/chord_transition_stats.json (machine-readable)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "experiments" / "results" / "chord_transitions_data.npz"
OUT_DIR = ROOT / "experiments" / "results"

PC_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]

rng = np.random.default_rng(42)


# ---- Helpers --------------------------------------------------------------
def row_normalise(counts: np.ndarray) -> np.ndarray:
    """P(target | source) per row; zero rows stay all-zero."""
    out = np.zeros_like(counts, dtype=np.float64)
    rs = counts.sum(axis=1, keepdims=True)
    mask = rs[:, 0] > 0
    out[mask] = counts[mask] / rs[mask]
    return out


def kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """D_KL(p || q) using only rows where p > 0."""
    out = 0.0
    for i in range(p.shape[0]):
        pi = p[i]
        if pi.sum() == 0:
            continue
        for j in range(p.shape[1]):
            if pi[j] <= 0:
                continue
            out += pi[j] * np.log((pi[j] + eps) / (q[i, j] + eps))
    return float(out)


def jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Macro-average row-wise Jensen-Shannon divergence in nats."""
    m = 0.5 * (p + q)
    return 0.5 * (kl(p, m, eps) + kl(q, m, eps)) / p.shape[0]


# ---- Bootstrap ------------------------------------------------------------
def bootstrap_ci(counts: np.ndarray, n_boot: int = 2000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise multinomial CIs for P(target | source)."""
    lo = np.zeros_like(counts, dtype=np.float64)
    mid = np.zeros_like(counts, dtype=np.float64)
    hi = np.zeros_like(counts, dtype=np.float64)
    for row in range(counts.shape[0]):
        n = int(counts[row].sum())
        if n == 0:
            continue
        probs = counts[row] / n
        samples = rng.multinomial(n, probs, size=n_boot) / n
        lo[row] = np.percentile(samples, 2.5, axis=0)
        mid[row] = np.percentile(samples, 50, axis=0)
        hi[row] = np.percentile(samples, 97.5, axis=0)
    return lo, mid, hi


# ---- GT self-consistency baseline ----------------------------------------
def gt_self_consistency(gt: np.ndarray, n_splits: int = 50) -> np.ndarray:
    """Split GT pairs into two random halves n_splits times and measure the
    JSD between halves each time. Returns array of n_splits JSD values.

    This is the 'same underlying distribution' noise floor: a perfect
    estimator of GT's true distribution would give JSD ≈ 0 to itself.
    """
    pairs = []
    for i in range(12):
        for j in range(12):
            pairs.extend([(i, j)] * int(gt[i, j]))
    pairs = np.array(pairs)
    jsds = np.zeros(n_splits)
    for s in range(n_splits):
        idx = rng.permutation(len(pairs))
        half = len(pairs) // 2
        h1, h2 = pairs[idx[:half]], pairs[idx[half:]]
        c1 = np.zeros((12, 12), dtype=np.int64)
        c2 = np.zeros((12, 12), dtype=np.int64)
        for a, b in h1:
            c1[a, b] += 1
        for a, b in h2:
            c2[a, b] += 1
        jsds[s] = jsd(row_normalise(c1), row_normalise(c2))
    return jsds


# ---- Main -----------------------------------------------------------------
def main() -> int:
    d = np.load(SRC)
    gt, mg = d["ground_truth"], d["model"]
    gt_prob = row_normalise(gt)
    mg_prob = row_normalise(mg)
    n_gt = int(gt.sum())
    n_mg = int(mg.sum())

    print(f"GT total pairs:   {n_gt:,}")
    print(f"Model total pairs: {n_mg:,}")
    print(f"Sample ratio (GT / Model): {n_gt / n_mg:.1f}×\n")

    # ---- Bootstrap CIs for the model ----
    print("[1/3] Bootstrapping model transition matrix (2000 resamples)…")
    mg_lo, mg_mid, mg_hi = bootstrap_ci(mg, n_boot=2000)

    # ---- GT self-consistency ----
    print("[2/3] Computing GT self-consistency (50 random halves)…")
    self_jsds = gt_self_consistency(gt, n_splits=50)
    print(f"  GT self-consistency JSD: {self_jsds.mean():.5f} ± {self_jsds.std():.5f}"
          f"   (median {np.median(self_jsds):.5f})")

    # ---- Compare GT vs Model ----
    model_vs_gt_jsd = jsd(gt_prob, mg_prob)
    model_vs_gt_kl = kl(gt_prob, mg_prob)
    uniform = np.ones((12, 12)) / 144
    uniform_prob = row_normalise(uniform)  # uniform within each row
    uniform_vs_gt_jsd = jsd(gt_prob, uniform_prob)
    uniform_vs_gt_kl = kl(gt_prob, uniform_prob)
    print(f"\n=== Divergence summary ===")
    print(f"  {'distribution A vs B':<40}  {'JSD':>10}  {'KL(A||B)':>10}")
    print(f"  {'GT vs uniform (zero-skill baseline)':<40}  "
          f"{uniform_vs_gt_jsd:>10.5f}  {uniform_vs_gt_kl:>10.5f}")
    print(f"  {'GT self-consistency (same-dist noise)':<40}  "
          f"{self_jsds.mean():>10.5f}  {'(n/a)':>10}")
    print(f"  {'GT vs Model':<40}  "
          f"{model_vs_gt_jsd:>10.5f}  {model_vs_gt_kl:>10.5f}")
    print(f"\n  → GT vs Model JSD ({model_vs_gt_jsd:.4f}) vs GT self-consistency "
          f"({self_jsds.mean():.4f})")
    ratio = model_vs_gt_jsd / max(self_jsds.mean(), 1e-9)
    print(f"  → ratio = {ratio:.1f}× larger than sampling-noise floor")

    # ---- Find which cells are SIGNIFICANTLY different ----
    # A cell is "significant" if the model's 95% CI doesn't contain GT's value.
    print(f"\n=== Cells where Model 95% CI does NOT contain GT ===")
    sig_count = 0
    sig_overuse = []
    sig_underuse = []
    for i in range(12):
        for j in range(12):
            lo, hi = mg_lo[i, j], mg_hi[i, j]
            gt_v = gt_prob[i, j]
            if gt_v > hi:        # GT > Model upper CI → model under-uses
                sig_underuse.append((i, j, gt_v - hi))
                sig_count += 1
            elif gt_v < lo:      # GT < Model lower CI → model over-uses
                sig_overuse.append((i, j, lo - gt_v))
                sig_count += 1
    print(f"  Total significantly-different cells: {sig_count}/144")
    print(f"  - Model significantly UNDER-uses: {len(sig_underuse)}")
    print(f"  - Model significantly OVER-uses:  {len(sig_overuse)}")
    print(f"\n  Top 10 OVER-use cells (model > GT, with margin):")
    sig_overuse.sort(key=lambda x: x[2], reverse=True)
    for i, j, margin in sig_overuse[:10]:
        print(f"    {PC_NAMES[i]} → {PC_NAMES[j]}:  "
              f"GT={gt_prob[i,j]*100:>5.1f}%   Model={mg_prob[i,j]*100:>5.1f}%")
    print(f"\n  Top 10 UNDER-use cells (model < GT, with margin):")
    sig_underuse.sort(key=lambda x: x[2], reverse=True)
    for i, j, margin in sig_underuse[:10]:
        print(f"    {PC_NAMES[i]} → {PC_NAMES[j]}:  "
              f"GT={gt_prob[i,j]*100:>5.1f}%   Model={mg_prob[i,j]*100:>5.1f}%")

    # ---- Plot ------------------------------------------------------------
    print(f"\n[3/3] Plotting…")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))

    # ---- Panel 1: per-cell deviation with bootstrap CIs ----
    # Show the cells where GT - Model is largest in magnitude, with error bars.
    # Rank by |delta| and show top 20.
    deltas = []
    for i in range(12):
        for j in range(12):
            d_val = mg_prob[i, j] - gt_prob[i, j]
            ci_lo = mg_lo[i, j]
            ci_hi = mg_hi[i, j]
            deltas.append((d_val, ci_lo - gt_prob[i, j],
                           ci_hi - gt_prob[i, j], i, j))
    deltas.sort(key=lambda x: abs(x[0]), reverse=True)

    ax = axes[0]
    top_n = 16
    labels = [f"{PC_NAMES[d[3]]}→{PC_NAMES[d[4]]}" for d in deltas[:top_n]]
    vals = [d[0] * 100 for d in deltas[:top_n]]
    # xerr must be non-negative: use absolute deviations from the point estimate
    errs = np.array([
        [(d[0] - d[1]) * 100 for d in deltas[:top_n]],
        [(d[2] - d[0]) * 100 for d in deltas[:top_n]],
    ])
    y = np.arange(top_n)
    colors = ["#d6604d" if v < 0 else "#1f77b4" for v in vals]
    ax.barh(y, vals, color=colors, alpha=0.85,
            xerr=errs, error_kw=dict(lw=1.2, capsize=3))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Δ P(target|source) (model − GT), percentage points", fontsize=10)
    ax.set_title(f"Top-{top_n} cells by |model − GT|\n"
                 f"(error bars = 95% bootstrap CI on the model's estimate)",
                 fontsize=10, pad=8)
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    # ---- Panel 2: bootstrap CI strip-plot for the top 5 transitions ----
    # Show how wide the model's CI is for representative cells.
    ax = axes[1]
    interesting = [
        (0, 7, "C→G (I→V, model over)"),
        (7, 0, "G→C (V→I, model under)"),
        (5, 0, "F→C (IV→I plagal, model under)"),
        (0, 5, "C→F (I→IV, model under)"),
        (5, 7, "F→G (IV→V, model over)"),
    ]
    for k, (i, j, lbl) in enumerate(interesting):
        # bootstrap distribution for just this cell
        n_total = int(mg.sum())
        flat = mg.flatten() / n_total
        # bootstrap only this cell - treat as binomial given row sum
        row_n = int(mg[i].sum())
        if row_n > 0:
            boot_p = rng.binomial(row_n, mg[i, j] / row_n,
                                  size=2000) / row_n
        else:
            boot_p = np.zeros(2000)
        # Spread vertically with offset
        offset = (k - len(interesting) / 2) * 0.18
        ax.scatter(boot_p * 100, np.full_like(boot_p, k) + offset,
                   s=5, alpha=0.25, color="#888")
        # GT marker
        ax.scatter([gt_prob[i, j] * 100], [k + offset],
                   s=120, color="#d6604d", marker="|", linewidths=3, zorder=5,
                   label="Ground truth" if k == 0 else None)
        # Model point estimate
        ax.scatter([mg_prob[i, j] * 100], [k + offset],
                   s=80, color="#1f77b4", marker="o", zorder=6,
                   label="Model estimate" if k == 0 else None)
        ax.text(0.99, k + offset, lbl, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9.5)
    ax.set_yticks([])
    ax.set_xlabel("P(target | source), %", fontsize=10)
    ax.set_title("Bootstrap distributions (2,000 resamples)\n"
                 "for five representative transitions", fontsize=10, pad=8)
    ax.set_xlim(-2, 55)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    # ---- Panel 3: divergence summary bar chart ----
    ax = axes[2]
    methods = [
        ("Uniform\n(zero skill)", uniform_vs_gt_jsd),
        ("GT vs GT\n(self-consistency)", self_jsds.mean()),
        ("Model vs GT\n(point estimate)", model_vs_gt_jsd),
    ]
    names = [m[0] for m in methods]
    vals = [m[1] for m in methods]
    colors = ["#999999", "#aaaaaa", "#1f77b4"]
    bars = ax.bar(range(len(methods)), vals, color=colors,
                  edgecolor="black", linewidth=0.8)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Jensen-Shannon divergence (nats)", fontsize=10)
    ax.set_title("Is Model vs GT bigger than\nthe sampling-noise floor?",
                 fontsize=10, pad=8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002,
                f"{v:.4f}", ha="center", fontsize=9)
    # If Model > GT-self, add a connecting arrow
    if vals[2] > vals[1]:
        ax.annotate(f"Model is {vals[2] / max(vals[1], 1e-9):.1f}× larger\n"
                    f"than GT self-consistency",
                    xy=(2, vals[2]), xytext=(1.0, vals[2] * 0.85),
                    ha="center", fontsize=9, color="#a00",
                    arrowprops=dict(arrowstyle="->", color="#a00", lw=1.0))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(0, max(vals) * 1.2)

    fig.suptitle(
        "Statistical significance of the GT vs Model chord-transition comparison",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_png = OUT_DIR / "chord_transition_stats.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\n✓ Wrote: {out_png}")

    # Save JSON for downstream consumption
    out_json = OUT_DIR / "chord_transition_stats.json"
    out_json.write_text(json.dumps({
        "status": "pending regeneration",
        "warning": (
            "statistics are corrected, but chord_transitions_data.npz was "
            "produced by the legacy non-autoregressive generator"
        ),
        "gt_total_pairs": n_gt,
        "model_total_pairs": n_mg,
        "gt_vs_uniform_jsd": uniform_vs_gt_jsd,
        "gt_vs_uniform_kl": uniform_vs_gt_kl,
        "gt_self_consistency_jsd_mean": float(self_jsds.mean()),
        "gt_self_consistency_jsd_std": float(self_jsds.std()),
        "gt_vs_model_jsd": model_vs_gt_jsd,
        "gt_vs_model_kl": model_vs_gt_kl,
        "sig_cells_total": int(sig_count),
        "sig_cells_model_over": len(sig_overuse),
        "sig_cells_model_under": len(sig_underuse),
    }, indent=2))
    print(f"✓ Wrote: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
