"""Temperature sweep for chord-transition analysis.

Run the model autoregressively at multiple sampling temperatures on the
same 130 test melodies, collect the chord-to-chord transition matrix at
each temperature, and compare with GT using Jensen-Shannon divergence.

Why this matters: at temperature T=0 (argmax) the model collapses to its
single most-likely continuation at every step. Higher T lets the model
explore its distribution. We want to know whether the gap we measured
between Model and GT is a property of the *learned distribution* or just
an artefact of the sampling setting.

Output:
    experiments/results/chord_transition_temperature.png  (heatmaps + JSD)
    experiments/results/chord_transition_temperature_data.npz
    experiments/results/chord_transition_temperature.json
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
CKPT = ROOT / "checkpoints" / "best_unified.pt"
OUT_DIR = ROOT / "experiments" / "results"

PC_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]

TEMPERATURES = [0.5, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0]
N_SONGS = 130
TOP_K = 40
BLOCK_SIZE = 256

rng = np.random.default_rng(0)


# ---- Math helpers (same as 17) ------------------------------------------
def row_normalise(counts: np.ndarray) -> np.ndarray:
    out = np.zeros_like(counts, dtype=np.float64)
    rs = counts.sum(axis=1, keepdims=True)
    mask = rs[:, 0] > 0
    out[mask] = counts[mask] / rs[mask]
    return out


def jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    def _kl(a, b):
        out = 0.0
        for i in range(a.shape[0]):
            ai = a[i]
            if ai.sum() == 0:
                continue
            for j in range(a.shape[1]):
                if ai[j] <= 0:
                    continue
                out += ai[j] * np.log((ai[j] + eps) / (b[i, j] + eps))
        return out
    m = 0.5 * (p + q)
    return 0.5 * (_kl(p, m) + _kl(q, m))


# ---- Data loading --------------------------------------------------------
def load_test_songs(n_songs: int) -> list[dict]:
    """Pull the first n_songs test songs from the raw Hooktheory cache."""
    p = CACHE / "raw_hooktheory_test.pkl"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found — needed for temperature sweep")
    with p.open("rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        songs = list(data.values())
    else:
        songs = list(data)
    return [s for s in songs if isinstance(s, dict)][:n_songs]


# ---- Model driver --------------------------------------------------------
def run_sweep(model, device, songs: list[dict]) -> dict[float, np.ndarray]:
    """For each temperature, autoregressively sample chord tokens from each
    song's frame-aligned prefix and count chord-to-chord transitions.

    Returns {T: 12x12 transition count matrix}.
    """
    import torch
    from src.melody_parser import (song_to_unrolled_sequence,
                                   MELODY_TOKEN_OFFSET)
    from src.chord_vocab import decode_chord

    results: dict[float, np.ndarray] = {}
    for T in TEMPERATURES:
        print(f"\n  === T={T} ===")
        counts = np.zeros((12, 12), dtype=np.int64)
        total_pairs = 0
        songs_used = 0
        model.eval()
        with torch.no_grad():
            for idx, song in enumerate(songs):
                melody = song.get("melody", [])
                harmony = song.get("harmony", [])
                tonic = song.get("tonic", 0)
                if len(melody) < 4 or not harmony:
                    continue
                try:
                    seq = song_to_unrolled_sequence(
                        melody, harmony, song.get("num_beats", 16),
                        tonic_pitch_class=tonic,
                    )
                except Exception:
                    continue
                seq = seq[:BLOCK_SIZE]
                x = torch.tensor([seq], dtype=torch.long, device=device)

                # Full-sequence forward pass (teacher-forcing logits)
                logits, _ = model(x)
                full_logits = logits[0]  # (T, vocab)

                # Sample chord tokens one at a time using top-k + temperature
                rel_roots: list[int] = []
                for t in range(full_logits.shape[0]):
                    step_logits = full_logits[t] / max(T, 1e-5)
                    if TOP_K is not None:
                        v, _ = torch.topk(step_logits, min(TOP_K, step_logits.size(-1)))
                        step_logits = torch.where(
                            step_logits < v[-1],
                            torch.full_like(step_logits, float("-inf")),
                            step_logits,
                        )
                    probs = torch.softmax(step_logits, dim=-1)
                    next_token = int(torch.multinomial(probs, num_samples=1).item())
                    if next_token < MELODY_TOKEN_OFFSET:
                        continue
                    try:
                        rel_root, _, _ = decode_chord(next_token, scale_pitch=0)
                        rel_roots.append(rel_root % 12)
                    except Exception:
                        continue

                # Deduplicate consecutive equal roots
                deduped = []
                for r in rel_roots:
                    if not deduped or deduped[-1] != r:
                        deduped.append(r)
                for a, b in zip(deduped, deduped[1:]):
                    counts[a, b] += 1
                    total_pairs += 1
                songs_used += 1
                if (idx + 1) % 25 == 0:
                    print(f"    processed {idx + 1}/{len(songs)} songs, "
                          f"pairs so far = {total_pairs}")

        print(f"  T={T}: {songs_used} songs · {total_pairs} chord-event pairs")
        results[T] = counts
    return results


# ---- Plot ----------------------------------------------------------------
def plot_sweep(gt_prob: np.ndarray,
               temp_results: dict[float, np.ndarray],
               out_png: Path) -> None:
    n_temps = len(TEMPERATURES)
    fig = plt.figure(figsize=(4.0 * n_temps + 4, 6.5))
    gs = fig.add_gridspec(2, n_temps, height_ratios=[3, 1.2], hspace=0.30,
                          wspace=0.25)
    axes_top = [fig.add_subplot(gs[0, k]) for k in range(n_temps)]
    ax_bot = fig.add_subplot(gs[1, :])

    jsds = []
    for k, T in enumerate(TEMPERATURES):
        prob = row_normalise(temp_results[T])
        ax = axes_top[k]
        im = ax.imshow(prob, cmap="viridis", vmin=0, vmax=0.30, aspect="equal")
        ax.set_xticks(range(12))
        ax.set_yticks(range(12))
        ax.set_xticklabels(PC_NAMES, fontsize=8)
        ax.set_yticklabels(PC_NAMES, fontsize=8)
        ax.set_xlabel("target", fontsize=9)
        ax.set_ylabel("source", fontsize=9)
        d = jsd(gt_prob, prob)
        jsds.append(d)
        ax.set_title(f"T = {T}\nJSD vs GT = {d:.3f}", fontsize=10, pad=6)
        # annotate top-3 cells
        flat = prob.flatten()
        top_idx = np.argsort(flat)[::-1][:3]
        for idx2 in top_idx:
            i, j = divmod(idx2, 12)
            v = flat[idx2]
            if v > 0.10:
                ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center",
                        fontsize=7.5, color="white", fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Bottom panel: JSD vs temperature curve
    ax = ax_bot
    ax.plot(TEMPERATURES, jsds, "-o", color="#1f77b4", lw=2, ms=8)
    # Add GT self-consistency and uniform baselines for reference
    ax.axhline(0.0227, color="#999999", linestyle="--", lw=1,
               label="GT self-consistency floor ≈ 0.023")
    ax.axhline(1.87, color="#cccccc", linestyle=":", lw=1,
               label="GT vs uniform ≈ 1.87")
    # Annotate the minimum
    k_min = int(np.argmin(jsds))
    ax.scatter([TEMPERATURES[k_min]], [jsds[k_min]], s=200, color="#d6604d",
               marker="*", zorder=5, edgecolor="black", lw=1)
    ax.annotate(f"best T = {TEMPERATURES[k_min]}\n(JSD = {jsds[k_min]:.3f})",
                xy=(TEMPERATURES[k_min], jsds[k_min]),
                xytext=(TEMPERATURES[k_min] + 0.15, jsds[k_min] - 0.15),
                fontsize=10, fontweight="bold", color="#a00",
                arrowprops=dict(arrowstyle="->", color="#a00", lw=1.0))
    ax.set_xlabel("Sampling temperature", fontsize=11)
    ax.set_ylabel("Jensen-Shannon divergence vs GT", fontsize=11)
    ax.set_title("How does temperature affect GT-vs-Model divergence?",
                 fontsize=11, pad=6)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_ylim(0, max(jsds) * 1.15)

    fig.suptitle(
        "Temperature sweep — does the Model→GT gap close at any T?",
        fontsize=13, fontweight="bold", y=1.00,
    )
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"✓ Wrote: {out_png}")


# ---- Main ----------------------------------------------------------------
def main() -> int:
    import torch
    sys.path.insert(0, str(ROOT))
    from src.model import GPTConfig, ChordGPT

    # Load GT
    d = np.load(OUT_DIR / "chord_transitions_data.npz")
    gt = d["ground_truth"]
    gt_prob = row_normalise(gt)

    # Load model + device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device: {device}")

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"] if isinstance(ckpt, dict) and "config" in ckpt else ckpt
    cfg = GPTConfig(**cfg_dict) if isinstance(cfg_dict, dict) else cfg_dict
    model = ChordGPT(cfg).to(device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    # Load songs
    print(f"loading {N_SONGS} test songs…")
    songs = load_test_songs(N_SONGS)

    # Run sweep
    print(f"sweeping temperatures {TEMPERATURES}…")
    results = run_sweep(model, device, songs)

    # Save raw data
    np.savez(OUT_DIR / "chord_transition_temperature_data.npz",
             **{f"T_{T}": m for T, m in results.items()},
             ground_truth=gt)

    # Compute and save JSON summary
    summary = {"temperatures": TEMPERATURES, "jsd_vs_gt": []}
    for T in TEMPERATURES:
        prob = row_normalise(results[T])
        summary["jsd_vs_gt"].append(float(jsd(gt_prob, prob)))
    summary["best_temperature"] = TEMPERATURES[int(np.argmin(summary["jsd_vs_gt"]))]
    (OUT_DIR / "chord_transition_temperature.json").write_text(
        json.dumps(summary, indent=2)
    )
    print("\n=== Summary ===")
    print(f"  T    JSD vs GT")
    for T, j in zip(TEMPERATURES, summary["jsd_vs_gt"]):
        marker = " ← best" if T == summary["best_temperature"] else ""
        print(f"  {T:.1f}  {j:.4f}{marker}")
    print(f"\n→ Recommended temperature: T = {summary['best_temperature']}"
          f"  (JSD {min(summary['jsd_vs_gt']):.4f})")

    # Plot
    plot_sweep(gt_prob, results, OUT_DIR / "chord_transition_temperature.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())