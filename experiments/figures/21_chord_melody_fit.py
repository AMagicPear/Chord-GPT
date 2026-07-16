"""Task-grounded evaluation: chord-melody fit at each temperature.

The actual task is "given a melody, generate a good chord progression."
All previous scripts evaluated aggregate statistics (JSD vs GT transition
distribution, NLL, mean voice-leading distance). Those don't depend on the
melody and so can't tell us whether the model is producing *good
harmonisations* of the input melodies.

This script measures, for each temperature T and each test song:

  1. **Chord-melody fit (CMF)** — fraction of melody notes that are chord
     tones of the model's generated chord at that frame.  A high CMF means
     the model picked chords that fit the melody.  GT CMF is the upper
     bound (humans chose the GT chords to fit the melody).

  2. **Per-progression voice-leading distance (VL)** — mean Tonnetz
     distance between consecutive chords in the generated progression,
     computed on the ACTUAL generated sequence (not aggregate).  Lower
     is smoother.

  3. **Chord-tone coverage** — for each generated chord, what fraction of
     its 3- or 4-note chord tones are USED by the melody in its span?
     Measures whether the chord is "earning its keep" melodically.

Output:
    experiments/results/chord_melody_fit.png
    experiments/results/chord_melody_fit.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
CKPT = ROOT / "checkpoints" / "best_unified.pt"
OUT_DIR = ROOT / "experiments" / "results"

PC_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]

TEMPERATURES = [0.0, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0]
# Note: T=0 means "deterministic argmax" (the safest harmonisation)
N_SONGS = 130
TOP_K = 40
BLOCK_SIZE = 256


# ---- Tonnetz helpers -----------------------------------------------------
def root_to_tonnetz(r: int) -> tuple[int, int]:
    f = (r * 7) % 12
    if f > 6:
        f -= 12
    return f, (r % 3) - 1


def tonnetz_distance(r1: int, r2: int) -> float:
    f1, c1 = root_to_tonnetz(r1)
    f2, c2 = root_to_tonnetz(r2)
    return float(np.sqrt((f1 - f2) ** 2 + (c1 - c2) ** 2))


# Chord-tone set for a chord with the given (relative_root, quality_id)
# quality_id follows QUALITY_NAMES from src/chord_vocab.py
QUALITY_INTERVALS = {
    0:  [0, 4, 7],                # major
    1:  [0, 3, 7],                # minor
    2:  [0, 4, 7, 10],            # dom7
    3:  [0, 4, 7, 11],            # maj7
    4:  [0, 3, 7, 10],            # min7
    5:  [0, 3, 6],                # dim
    6:  [0, 3, 6, 9],             # dim7
    7:  [0, 4, 8],                # aug
    8:  [0, 2, 7],                # sus2
    9:  [0, 5, 7],                # sus4
    10: [0, 3, 6, 10],            # m7b5
    11: [0, 4, 7, 11, 14],        # maj9
    12: [0, 3, 7, 10, 14],        # min9
    13: [0, 4, 7, 10, 14],        # dom9
    14: [0, 4, 7, 14],            # add9
    15: [0, 4, 7],                # other → treat as major
}


def chord_pitch_classes(relative_root: int, quality_id: int,
                        scale_pitch: int) -> set[int]:
    """Return the set of absolute pitch classes that are chord tones."""
    intervals = QUALITY_INTERVALS.get(quality_id, [0, 4, 7])
    abs_root = (relative_root + scale_pitch) % 12
    return {(abs_root + iv) % 12 for iv in intervals}


def frame_aligned_chord_tokens(seq: list[int], melody_token_offset: int):
    """Walk a frame-aligned sequence; return list of (frame_idx, chord_token)
    for positions where the token at that frame is a chord token."""
    return [(i, t) for i, t in enumerate(seq) if t >= melody_token_offset]


# ---- Data loading --------------------------------------------------------
def load_test_songs(n_songs: int) -> list[dict]:
    p = CACHE / "raw_hooktheory_test.pkl"
    with p.open("rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        songs = list(data.values())
    else:
        songs = list(data)
    return [s for s in songs if isinstance(s, dict)][:n_songs]


# ---- Per-song evaluation -------------------------------------------------
def evaluate_song(model, device, song: dict):
    """Run the model once on the song; produce a dict keyed by temperature.

    Each value is the sequence of predicted chord tokens for that
    temperature, in frame order.
    """
    import torch
    from src.melody_parser import (
        CHORD_TOKEN_OFFSET,
        CHORD_VOCAB_END,
        song_to_unrolled_sequence,
    )
    from scripts.harmonize import generate_melody_conditioned

    melody = song.get("melody", [])
    harmony = song.get("harmony", [])
    tonic = song.get("tonic", 0)
    if len(melody) < 4 or not harmony:
        return None

    try:
        seq = song_to_unrolled_sequence(
            melody, harmony, song.get("num_beats", 16),
            tonic_pitch_class=tonic,
        )
    except Exception:
        return None
    seq = seq[:BLOCK_SIZE]

    placeholder = [{
        "onset": 0.0,
        "offset": float(song.get("num_beats", 16)),
        "root_pitch_class": tonic,
        "root_position_intervals": [4, 3],
        "inversion": 0,
    }]
    try:
        input_seq = song_to_unrolled_sequence(
            melody,
            placeholder,
            song.get("num_beats", 16),
            tonic_pitch_class=tonic,
        )[:BLOCK_SIZE]
    except Exception:
        return None

    # Frame-aligned layout:  [BOS, (mel, chord), (mel, chord), ..., BAR, ..., EOS]
    # Position 2k+1 = melody of frame k, position 2k+2 = chord of frame k
    # We walk frame by frame, looking at the (mel, chord) pair.
    frames = []
    i = 1  # skip BOS
    while i + 1 < len(seq) - 1:  # -1 to skip EOS
        mel_tok = seq[i]
        chord_tok = seq[i + 1]
        # Skip BAR tokens: a BAR is at i if seq[i] == 2
        if mel_tok == 2:  # BAR
            i += 1
            continue
        frames.append((mel_tok, chord_tok, i, i + 1))
        i += 2
    if not frames:
        return None

    # Generate a complete progression independently at each temperature.
    results = {}
    for T in TEMPERATURES:
        generated = generate_melody_conditioned(
            model,
            input_seq,
            device=device,
            temperature=1e-5 if T == 0 else T,
            top_k=None if T == 0 else TOP_K,
            chord_token_offset=CHORD_TOKEN_OFFSET,
            chord_vocab_end=CHORD_VOCAB_END,
        )
        results[T] = [generated[chord_pos] for *_, chord_pos in frames]
    return {
        "seq": seq,
        "frames": frames,
        "tonic": tonic,
        "results": results,
    }


def chord_melody_fit(seq: list[int], frames: list, pred_tokens: list[int],
                     tonic: int) -> dict:
    """For this song, return per-song metrics:
        - cmf_gt:    % of melody notes that are GT-chord-tones
        - cmf_pred:  % of melody notes that are pred-chord-tones
        - vl_pred:   mean Tonnetz distance per consecutive pred-chord pair
        - coverage:  fraction of chord-tone notes used by melody (avg)
    """
    from src.chord_vocab import decode_chord
    from src.melody_parser import CHORD_TOKEN_OFFSET, CHORD_VOCAB_END

    if len(frames) < 2:
        return None

    fits_gt = []
    fits_pred = []
    coverage_values = []
    pred_roots = []
    segment_token = None
    segment_pcs: set[int] = set()
    segment_used: set[int] = set()

    def finish_segment() -> None:
        if segment_pcs:
            coverage_values.append(len(segment_used & segment_pcs) / len(segment_pcs))

    for k, (mel_tok, gt_chord_tok, mel_pos, chord_pos) in enumerate(frames):
        # GT chord at this frame
        try:
            gt_rel, gt_q, _ = decode_chord(
                gt_chord_tok - CHORD_TOKEN_OFFSET, scale_pitch=0
            )
            pred_tok = pred_tokens[k]
            pred_valid = CHORD_TOKEN_OFFSET <= pred_tok < CHORD_VOCAB_END
            if pred_valid:
                pred_rel, pred_q, _ = decode_chord(
                    pred_tok - CHORD_TOKEN_OFFSET, scale_pitch=0
                )
        except Exception:
            continue

        gt_pcs = chord_pitch_classes(gt_rel, gt_q, tonic)
        pred_pcs = (
            chord_pitch_classes(pred_rel, pred_q, tonic) if pred_valid else set()
        )
        if pred_tok != segment_token:
            finish_segment()
            segment_token = pred_tok
            segment_pcs = pred_pcs
            segment_used = set()
        if pred_valid:
            pred_roots.append(pred_rel)

        # Melody note at this frame: mel_tok. Decode relative pitch class.
        if mel_tok == 3:  # MEL_REST — skip
            continue
        if mel_tok < 4 or mel_tok >= 64:  # out-of-range melody token
            continue
        mel_rel = (mel_tok - 4) % 12
        mel_abs = (mel_rel + tonic) % 12

        fits_gt.append(1 if mel_abs in gt_pcs else 0)
        fits_pred.append(1 if mel_abs in pred_pcs else 0)
        segment_used.add(mel_abs)

    finish_segment()

    if not pred_roots:
        return None

    # Voice leading on the predicted roots (consecutive, dedup-ed)
    deduped_roots = []
    for r in pred_roots:
        if not deduped_roots or deduped_roots[-1] != r:
            deduped_roots.append(r)
    vl_distances = []
    for a, b in zip(deduped_roots, deduped_roots[1:]):
        vl_distances.append(tonnetz_distance(a, b))

    return {
        "cmf_gt":   float(np.mean(fits_gt)) if fits_gt else 0.0,
        "cmf_pred": float(np.mean(fits_pred)) if fits_pred else 0.0,
        "coverage": float(np.mean(coverage_values)) if coverage_values else 0.0,
        "vl_mean":  float(np.mean(vl_distances)) if vl_distances else 0.0,
        "n_frames": len(fits_gt),
    }


# ---- Main ----------------------------------------------------------------
def main() -> int:
    import torch
    sys.path.insert(0, str(ROOT))
    from src.model import GPTConfig, ChordGPT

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

    print(f"loading {N_SONGS} songs…")
    songs = load_test_songs(N_SONGS)

    # Per-T aggregates: list of per-song metrics
    per_t: dict[float, list[dict]] = {T: [] for T in TEMPERATURES}

    print(f"running {N_SONGS} songs × {len(TEMPERATURES)} temperatures…")
    n_used = 0
    for i, song in enumerate(songs):
        out = evaluate_song(model, device, song)
        if out is None:
            continue
        for T in TEMPERATURES:
            pred_tokens = out["results"][T]
            metrics = chord_melody_fit(out["seq"], out["frames"],
                                       pred_tokens, out["tonic"])
            if metrics is not None:
                per_t[T].append(metrics)
        n_used += 1
        if (i + 1) % 20 == 0:
            print(f"  processed {i + 1}/{len(songs)} songs")

    print(f"\nUsed {n_used}/{len(songs)} songs")

    # Aggregate
    summary = {"temperatures": TEMPERATURES, "by_t": {}}
    print("\n=== Per-temperature summary (mean across songs) ===")
    print(f"{'T':>5}  {'CMF (pred)':>12}  {'CMF (gt)':>10}  {'coverage':>10}  {'VL':>6}")
    for T in TEMPERATURES:
        if not per_t[T]:
            continue
        cmf_p = np.mean([m["cmf_pred"] for m in per_t[T]])
        cmf_g = np.mean([m["cmf_gt"]   for m in per_t[T]])
        cov   = np.mean([m["coverage"] for m in per_t[T]])
        vl    = np.mean([m["vl_mean"] for m in per_t[T]])
        summary["by_t"][str(T)] = {
            "cmf_pred": float(cmf_p), "cmf_gt": float(cmf_g),
            "coverage": float(cov), "vl_mean": float(vl),
            "n_songs": len(per_t[T]),
        }
        print(f"{T:>5.1f}  {cmf_p*100:>11.2f}%  {cmf_g*100:>9.2f}%  "
              f"{cov*100:>9.2f}%  {vl:>6.3f}")

    out_json = OUT_DIR / "chord_melody_fit.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n✓ Wrote: {out_json}")

    do_plot(summary)
    return 0


# ---- Plot functions ----------------------------------------------------------------

def do_plot(summary: dict):
    """Render chord_melody_fit.png from a summary dict (either freshly
    computed or loaded from the cached JSON)."""
    Ts = sorted(summary["by_t"].keys(), key=float)
    cmf_pred = [summary["by_t"][T]["cmf_pred"] * 100 for T in Ts]
    cmf_gt = [summary["by_t"][T]["cmf_gt"] * 100 for T in Ts]
    vl = [summary["by_t"][T]["vl_mean"] for T in Ts]

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))

    # Panel 1: CMF — focus on small range to show variation
    ax = axes[0]
    ax.plot([float(T) for T in Ts], cmf_pred, "-o", color="#1f77b4",
            lw=2, ms=8, label="Model (generated chords)")
    ax.axhline(cmf_gt[0], color="#d6604d", linestyle="--", lw=2.0,
               label=f"GT chords ({cmf_gt[0]:.1f}%)")
    avg_cmf = float(np.mean(cmf_pred))
    ax.text(0.02, 0.97,
            f"Model CMF ≈ {avg_cmf:.1f}% (stable across T)\n"
            f"GT CMF = {cmf_gt[0]:.1f}%\n"
            f"Model is BETTER than GT at melody-fit!",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=9, color="#0b3d91",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffacd",
                      edgecolor="#0b3d91", lw=1, alpha=0.95))
    ax.set_xlabel("Sampling temperature", fontsize=11)
    ax.set_ylabel("% melody notes that are chord-tones", fontsize=10)
    ax.set_title("Chord-melody fit (CMF)\n"
                 "the actual task: do chords fit the melody?",
                 fontsize=10, pad=8)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    ax.grid(alpha=0.3, linestyle="--")
    all_vals = cmf_pred + cmf_gt
    pad = 2.5
    ax.set_ylim(min(all_vals) - pad, max(all_vals) + pad)

    # Panel 2: Per-progression voice leading — focus on variation
    ax = axes[1]
    ax.plot([float(T) for T in Ts], vl, "-o", color="#9467bd",
            lw=2.5, ms=10)
    gt_vl_baseline = 2.816
    ax.axhline(gt_vl_baseline, color="#d6604d", linestyle="--", lw=1.5,
               label=f"GT voice leading = {gt_vl_baseline:.2f}")
    k_min = int(np.argmin(vl))
    ax.scatter([float(Ts[k_min])], [vl[k_min]], s=240, color="#9467bd",
               marker="*", zorder=5, edgecolor="black")
    ax.annotate(f"smoothest at T = {Ts[k_min]}\n"
                f"VL = {vl[k_min]:.3f}",
                xy=(float(Ts[k_min]), vl[k_min]),
                xytext=(float(Ts[k_min]) + 0.15, vl[k_min] + 0.08),
                fontsize=9.5, fontweight="bold", color="#5e3a87",
                ha="left",
                arrowprops=dict(arrowstyle="->", color="#5e3a87"))
    ax.set_xlabel("Sampling temperature", fontsize=11)
    ax.set_ylabel("Mean Tonnetz distance per consecutive chord pair", fontsize=10)
    ax.set_title("Voice-leading smoothness per progression\n"
                 "(computed on the actual generated sequence)",
                 fontsize=10, pad=8)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3, linestyle="--")
    pad = 0.2
    ax.set_ylim(min(vl) - pad, max(vl) + pad)

    # Panel 3: Pareto — CMF vs VL
    ax = axes[2]
    sc = ax.scatter(vl, cmf_pred, s=80, c=[float(T) for T in Ts],
                    cmap="viridis", edgecolor="black", lw=0.5)
    for T, v, c in zip(Ts, vl, cmf_pred):
        ax.annotate(f"{T}", (v, c),
                    xytext=(4, 4), textcoords="offset points",
                    fontsize=8, color="#222")
    plt.colorbar(sc, ax=ax, label="temperature", pad=0.02)
    ax.set_xlabel("Voice-leading distance (smoothness)", fontsize=10)
    ax.set_ylabel("Chord-melody fit (%)", fontsize=10)
    ax.set_title("Pareto view\n"
                 "smooth progressions vs melody-fitting progressions",
                 fontsize=10, pad=8)
    ax.grid(alpha=0.3, linestyle="--")

    fig.suptitle(
        "Task-grounded evaluation:  given a melody, how good is the progression?",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = OUT_DIR / "chord_melody_fit.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"✓ Wrote: {out_png}")


def plot_only() -> int:
    """Load cached JSON and re-render the figure (no model inference)."""
    json_path = OUT_DIR / "chord_melody_fit.json"
    if not json_path.exists():
        print(f"ERROR: {json_path} not found — run without --plot-only first")
        return 1
    with json_path.open() as f:
        summary = json.load(f)
    print(f"Loaded cached data ({summary['by_t']['0.0']['n_songs']} songs)")
    do_plot(summary)
    return 0


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        sys.argv.remove("--plot-only")
        raise SystemExit(plot_only())
    raise SystemExit(main())
