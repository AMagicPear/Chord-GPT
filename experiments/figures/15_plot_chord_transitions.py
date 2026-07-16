"""Chord transition heatmap for the Chord-GPT video.

Counts (root_i → root_j) transitions in two parallel corpora and renders
them as 12×12 heatmaps so the listener can see at a glance which chord
moves are common in pop music, and whether the model learned to use them.

  - Ground truth: walks every chord pair in cache/raw_hooktheory_test.pkl
    (and cache/std_metrics_test_annotations.pkl as a fallback), with
    each chord normalised to its relative root (mod song tonic).

  - Model-generated: runs the trained Tonnetz model autoregressively on
    the same melodies (top-k = 40, T = 1.0) and counts its chord-token
    transitions. Quality is dropped — only the (root_i → root_j) count
    matters for the visualisation.

The two 12×12 matrices are plotted side-by-side as heatmaps, plus a
delta panel that highlights which cells the model over-uses or under-uses
versus the ground truth.

Output:
    experiments/results/chord_transitions.png
    experiments/results/chord_transitions_data.npz
"""
from __future__ import annotations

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


# ---- Helpers --------------------------------------------------------------
def to_relative_root(root_pitch_class: int, tonic: int) -> int:
    return (root_pitch_class - tonic) % 12


def collect_ground_truth_transitions(data_paths: list[Path]) -> np.ndarray:
    """Walk each song's harmony list, count (prev_root, next_root) pairs.

    IMPORTANT — Hooktheory's harmony list can contain *adjacent* entries
    with the same root when a chord is held across a structural boundary
    (e.g. the annotator splits an 8-bar I chord into two 4-bar entries).
    Counting (h[i], h[i+1]) over the raw list inflates the diagonal by
    ~22% with held-chord duplicates that don't represent a real change.

    To make GT comparable with the model count (which already collapses
    consecutive duplicates from its frame-aligned output), we apply the
    same collapse here. Every (h[i], h[i+1]) pair after collapse is a
    real *chord-event transition* in the song.
    """
    counts = np.zeros((12, 12), dtype=np.int64)
    total_pairs = 0
    raw_entries = 0
    songs_used = 0

    for path in data_paths:
        if not path.exists():
            print(f"  skip (missing): {path}")
            continue
        with path.open("rb") as f:
            songs = pickle.load(f)
        if isinstance(songs, dict):
            iter_songs = songs.values()
        else:
            iter_songs = songs

        for song in iter_songs:
            if not isinstance(song, dict):
                continue
            harmony = song.get("harmony", [])
            tonic = song.get("tonic", 0)
            if len(harmony) < 2:
                continue
            roots = [to_relative_root(c["root_pitch_class"], tonic)
                     for c in harmony]
            raw_entries += len(roots)
            # Collapse consecutive equal roots — removes Hooktheory's
            # split-held-chord entries so what's left is one entry per
            # distinct chord event.
            deduped = []
            for r in roots:
                if not deduped or deduped[-1] != r:
                    deduped.append(r)
            for a, b in zip(deduped, deduped[1:]):
                counts[a, b] += 1
                total_pairs += 1
            songs_used += 1

    print(f"  ground-truth: {songs_used} songs · {raw_entries} raw harmony entries"
          f" → {total_pairs} chord-event pairs (after collapse)")
    return counts


def collect_model_transitions(model, vocab, device, n_songs: int = 200,
                              block_size: int = 256,
                              test_data_paths: list[Path] | None = None) -> tuple[np.ndarray, int]:
    """Run the Tonnetz model autoregressively on n_songs test melodies
    and count its chord-to-chord transitions.

    Returns (counts_matrix, n_songs_used).
    """
    import torch  # local import — only needed when actually running

    from src.melody_parser import (
        CHORD_TOKEN_OFFSET,
        CHORD_VOCAB_END,
        is_chord_token,
        song_to_unrolled_sequence,
    )
    from scripts.harmonize import generate_melody_conditioned

    # 1. Load test set directly from the pkl cache (same source as GT)
    if test_data_paths is None:
        test_data_paths = [CACHE / "raw_hooktheory_test.pkl"]
    all_songs = []
    for path in test_data_paths:
        if not path.exists():
            continue
        with path.open("rb") as f:
            songs = pickle.load(f)
        if isinstance(songs, dict):
            all_songs.extend(songs.values())
        else:
            all_songs.extend(songs)
    if not all_songs:
        print("  no test songs found")
        return np.zeros((12, 12), dtype=np.int64), 0

    counts = np.zeros((12, 12), dtype=np.int64)
    total_pairs = 0
    songs_used = 0
    n_to_try = min(n_songs, len(all_songs))
    print(f"  model: running autoregressive generation on {n_to_try} songs…")

    model.eval()
    with torch.no_grad():
        for idx in range(n_to_try):
            song = all_songs[idx]
            if not isinstance(song, dict):
                continue
            melody = song.get("melody", [])
            harmony = song.get("harmony", [])
            tonic = song.get("tonic", 0)
            if len(melody) < 4 or not harmony:
                continue

            placeholder = [{
                "onset": 0.0,
                "offset": float(song.get("num_beats", 16)),
                "root_pitch_class": tonic,
                "root_position_intervals": [4, 3],
                "inversion": 0,
            }]
            try:
                seq = song_to_unrolled_sequence(
                    melody, placeholder, song.get("num_beats", 16),
                    tonic_pitch_class=tonic,
                )
            except Exception:
                continue

            # Truncate to model block size
            seq = seq[:block_size]
            try:
                generated = generate_melody_conditioned(
                    model,
                    seq,
                    device=device,
                    temperature=1.0,
                    top_k=40,
                    chord_token_offset=CHORD_TOKEN_OFFSET,
                    chord_vocab_end=CHORD_VOCAB_END,
                )
            except Exception:
                continue

            chord_tokens = [tok for tok in generated if is_chord_token(tok)]

            # Decode to relative roots
            rel_roots = []
            for ct in chord_tokens:
                try:
                    rel_root, _, _ = vocab.decode_chord(
                        ct - CHORD_TOKEN_OFFSET, scale_pitch=0
                    )
                    rel_roots.append(rel_root % 12)
                except Exception:
                    continue

            # Deduplicate consecutive equal roots so we count actual chord
            # changes (the same way the harmony list does for ground truth).
            # Without this the diagonal would dominate because the frame-
            # aligned sequence repeats the same chord at every 16th-note frame.
            deduped = []
            for r in rel_roots:
                if not deduped or deduped[-1] != r:
                    deduped.append(r)

            for a, b in zip(deduped, deduped[1:]):
                counts[a, b] += 1
                total_pairs += 1
            songs_used += 1
            if (idx + 1) % 25 == 0:
                print(f"    processed {idx + 1}/{n_to_try} songs, "
                      f"pairs so far = {total_pairs}")

    print(f"  model: {songs_used} songs · {total_pairs} chord pairs")
    return counts, songs_used


def plot_heatmaps(gt: np.ndarray, mg: np.ndarray | None, out_png: Path) -> None:
    panels = 3 if mg is not None else 1
    fig, axes = plt.subplots(1, panels, figsize=(5.5 * panels + 1, 6),
                             squeeze=False)
    axes = axes[0]  # now always a 1-D iterable

    def draw(ax, mat, title, *, cmap="viridis", vmin=None, vmax=None,
             fmt="{v:,}"):
        """Plot a 12×12 heatmap. `vmax=None` ⇒ independent scale per panel."""
        if vmin is None:
            vmin = 0
        if vmax is None:
            vmax = mat.max() if mat.max() > 0 else 1
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_xticks(range(12))
        ax.set_yticks(range(12))
        ax.set_xticklabels(PC_NAMES, fontsize=10)
        ax.set_yticklabels(PC_NAMES, fontsize=10)
        ax.set_xlabel("target chord (relative root)", fontsize=10)
        ax.set_ylabel("source chord (relative root)", fontsize=10)
        ax.set_title(title, fontsize=11, pad=8)
        # annotate every non-zero cell
        for i in range(12):
            for j in range(12):
                v = mat[i, j]
                if v == 0:
                    continue
                txt_color = "white" if v > (vmax * 0.55) else "#222"
                txt = fmt.format(v=v)
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=7.5, color=txt_color)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ----- Panel 1: GT absolute counts (independent scale) ----------------
    draw(axes[0], gt, "Ground truth\n(Hooktheory test, relative pitch)",
         cmap="viridis")

    if mg is not None and panels == 3:
        # ----- Panel 2: Model absolute counts (independent scale) -------
        # Each panel uses its OWN vmax so the smaller panel's structure is
        # visible. The cell annotations carry the raw count for fair
        # comparison; the colour now shows within-panel pattern.
        draw(axes[1], mg,
             f"Model-generated\n(autoregressive, T=1.0, "
             f"{int(mg.sum()):,} pairs)",
             cmap="viridis")

        # ----- Panel 3: log2 ratio (scale-invariant delta) --------------
        eps = 1.0
        log_ratio = np.log2((mg + eps) / (gt + eps))
        log_ratio = np.clip(log_ratio, -1.5, 1.5)
        im = axes[2].imshow(log_ratio, cmap="RdBu_r", vmin=-1.5, vmax=1.5,
                            aspect="equal")
        axes[2].set_xticks(range(12))
        axes[2].set_yticks(range(12))
        axes[2].set_xticklabels(PC_NAMES, fontsize=10)
        axes[2].set_yticklabels(PC_NAMES, fontsize=10)
        axes[2].set_xlabel("target chord (relative root)", fontsize=10)
        axes[2].set_ylabel("source chord (relative root)", fontsize=10)
        axes[2].set_title("log₂(model / ground-truth)\nred = over-used, blue = under-used",
                          fontsize=10, pad=8)
        for i in range(12):
            for j in range(12):
                v = log_ratio[i, j]
                if abs(v) < 0.05:
                    continue
                txt_color = "white" if abs(v) > 0.9 else "#222"
                axes[2].text(j, i, f"{v:+.1f}", ha="center", va="center",
                             fontsize=7, color=txt_color)
        plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04,
                     label="log₂ ratio")

    fig.suptitle(
        "Chord-to-chord transitions in pop songs (relative pitch)",
        fontsize=13, fontweight="bold", y=1.00,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"✓ Wrote: {out_png}")


def row_normalize(counts: np.ndarray) -> np.ndarray:
    """Turn each row into a probability distribution P(target | source).

    Rows that sum to 0 are left as all-zeros (no data).
    """
    out = np.zeros_like(counts, dtype=np.float64)
    row_sums = counts.sum(axis=1, keepdims=True)
    mask = row_sums[:, 0] > 0
    out[mask] = counts[mask] / row_sums[mask]
    return out


def plot_transition_probabilities(gt: np.ndarray, mg: np.ndarray | None,
                                  out_png: Path) -> None:
    """Second figure: each cell = P(target | source).

    Fair comparison across GT vs Model regardless of how many pairs each
    side has. If the model has learned pop-music preferences, the two
    panels should look similar.
    """
    gt_prob = row_normalize(gt)
    mg_prob = row_normalize(mg) if mg is not None else None

    panels = 3 if mg_prob is not None else 1
    fig, axes = plt.subplots(1, panels, figsize=(5.5 * panels + 1, 6),
                             squeeze=False)
    axes = axes[0]

    def draw(ax, prob, title):
        im = ax.imshow(prob, cmap="viridis", vmin=0, vmax=0.30, aspect="equal")
        ax.set_xticks(range(12))
        ax.set_yticks(range(12))
        ax.set_xticklabels(PC_NAMES, fontsize=10)
        ax.set_yticklabels(PC_NAMES, fontsize=10)
        ax.set_xlabel("target chord", fontsize=10)
        ax.set_ylabel("source chord", fontsize=10)
        ax.set_title(title, fontsize=11, pad=8)
        for i in range(12):
            for j in range(12):
                v = prob[i, j]
                if v < 0.01:
                    continue
                txt_color = "white" if v > 0.16 else "#222"
                ax.text(j, i, f"{v * 100:.0f}%", ha="center", va="center",
                        fontsize=7.5, color=txt_color, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label="P(target | source)")

    draw(axes[0], gt_prob, "Ground truth\nP(target | source)")
    if mg_prob is not None and panels == 3:
        draw(axes[1], mg_prob,
             f"Model-generated\nP(target | source)")

        # Delta: absolute difference in probability, clipped to [-0.20, +0.20]
        diff = mg_prob - gt_prob
        diff = np.clip(diff, -0.20, +0.20)
        im = axes[2].imshow(diff, cmap="RdBu_r", vmin=-0.20, vmax=+0.20,
                            aspect="equal")
        axes[2].set_xticks(range(12))
        axes[2].set_yticks(range(12))
        axes[2].set_xticklabels(PC_NAMES, fontsize=10)
        axes[2].set_yticklabels(PC_NAMES, fontsize=10)
        axes[2].set_xlabel("target chord", fontsize=10)
        axes[2].set_ylabel("source chord", fontsize=10)
        axes[2].set_title("Δ P(target|source)\n(model − ground truth)",
                          fontsize=10, pad=8)
        for i in range(12):
            for j in range(12):
                v = diff[i, j]
                if abs(v) < 0.01:
                    continue
                txt_color = "white" if abs(v) > 0.10 else "#222"
                axes[2].text(j, i, f"{v * 100:+.0f}%",
                             ha="center", va="center", fontsize=7,
                             color=txt_color)
        plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04,
                     label="Δ probability")

    fig.suptitle(
        "Chord transition preferences: P(target | source)",
        fontsize=13, fontweight="bold", y=1.00,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"✓ Wrote: {out_png}")


# ---- Main -----------------------------------------------------------------
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Loading ground-truth chord transitions…")
    gt_paths = [
        CACHE / "raw_hooktheory_test.pkl",
        CACHE / "std_metrics_test_annotations.pkl",
        CACHE / "free_gen_test_annotations.pkl",
    ]
    gt = collect_ground_truth_transitions(gt_paths)

    print("\n[2/3] Loading model + collecting model-generated transitions…")
    mg: np.ndarray | None = None
    try:
        import torch
        sys.path.insert(0, str(ROOT))
        from src.model import GPTConfig, ChordGPT
        from src.chord_vocab import decode_chord

        # Pick the best device available — CUDA > MPS > CPU
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        ckpt = torch.load(CKPT, map_location=device, weights_only=False)
        cfg_dict = ckpt["config"] if isinstance(ckpt, dict) and "config" in ckpt else ckpt
        cfg = GPTConfig(**cfg_dict) if isinstance(cfg_dict, dict) else cfg_dict
        model = ChordGPT(cfg).to(device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
        else:
            model.load_state_dict(ckpt)
        model.eval()
        print(f"  device={device} · vocab={cfg.vocab_size}")

        # vocab is just the encoding/decoding functions
        vocab = type("V", (), {
            "decode_chord": staticmethod(decode_chord),
        })()
        mg, _ = collect_model_transitions(model, vocab, device, n_songs=150)
    except Exception as e:
        print(f"  ⚠ model step failed: {type(e).__name__}: {e}")
        print("  → falling back to ground-truth-only figure")

    # Save raw data
    np.savez(OUT_DIR / "chord_transitions_data.npz",
             ground_truth=gt, model=mg if mg is not None else np.zeros_like(gt))

    print("\n[3/3] Plotting…")
    plot_heatmaps(gt, mg, OUT_DIR / "chord_transitions.png")
    plot_transition_probabilities(gt, mg, OUT_DIR / "chord_transitions_prob.png")

    # Print top-10 transitions
    print("\n=== Top-10 ground-truth transitions ===")
    pairs = []
    for i in range(12):
        for j in range(12):
            if gt[i, j] > 0:
                pairs.append((gt[i, j], PC_NAMES[i], PC_NAMES[j]))
    pairs.sort(reverse=True)
    for count, src, dst in pairs[:10]:
        print(f"  {src:>3} → {dst:<3}  {count:>6,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
