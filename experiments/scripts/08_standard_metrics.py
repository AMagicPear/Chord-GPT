"""Phase 4B: Standard 6 quality metrics for melody harmonization.

Computes the six standard metrics defined by Yeh et al. (2021) and
used by AutoHarmonizer (Wu 2023), Sun et al. (2021), and others:

  1. CTnCTR — Chord Tone to non-Chord Tone Ratio (higher = better fit)
  2. PCS   — Pitch Class Similarity (higher = better fit)
  3. MCTD  — Melody-Chord Tonal Distance (lower = better fit)
  4. CHE   — Chord Histogram Entropy (higher = more diverse)
  5. CC    — Chord Count (more chords = more diverse)
  6. CTD   — Chord Tonal Distance (distance between consecutive chords)

We compute these for:
  - The ground-truth (human-annotated) chord progressions
  - The model-generated chord progressions (from free-generation eval)

This gives a direct comparison that shows how closely the model's
outputs match the statistical profile of human harmonizations.

Outputs: experiments/results/standard_metrics.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from src.chord_vocab import decode_chord
from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    is_chord_token,
    is_melody_token,
    song_to_unrolled_sequence,
)
from src.model import GPTConfig, ChordGPT

import scripts.harmonize as _harm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt")
    p.add_argument("--n-songs", type=int, default=200,
                   help="Number of test songs")
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--temperatures", default="0.0,0.3,1.0",
                   help="Comma-separated temperatures to evaluate")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="experiments/results/standard_metrics.json")
    return p.parse_args()


def pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
SPLIT_ALIASES = {"train": "TRAIN", "val": "VALID", "test": "TEST"}


def load_test_annotations(data_path="data/Hooktheory.json.gz",
                          cache_dir="cache") -> dict[str, dict]:
    cache_path = Path(cache_dir) / "std_metrics_test_annotations.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as fh:
            return pickle.load(fh)
    out = {}
    with gzip.open(data_path, "rt") as fh:
        data = json.load(fh)
    for song_id, payload in data.items():
        if payload.get("split") != SPLIT_ALIASES["test"]:
            continue
        annot = payload.get("annotations", {})
        melody = annot.get("melody") or []
        harmony = annot.get("harmony") or []
        keys = annot.get("keys") or []
        if not harmony or not keys:
            continue
        num_beats = int(annot.get("num_beats") or 0)
        if num_beats <= 0 and harmony:
            num_beats = max(int(c["offset"]) for c in harmony)
        if num_beats <= 0:
            continue
        out[song_id] = {
            "melody": melody,
            "harmony": harmony,
            "num_beats": num_beats,
            "tonic": int(keys[0]["tonic_pitch_class"]) % 12,
        }
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(out, fh)
    return out


# ---------------------------------------------------------------------------
# Chord type extraction (for CHE, CC)
# ---------------------------------------------------------------------------
def chord_root(token: int) -> int:
    """Return relative root pitch class from a token in the full vocab."""
    if not is_chord_token(token):
        return -1
    chord_id = token - CHORD_TOKEN_OFFSET
    root, _, _ = decode_chord(chord_id)
    return root


def chord_quality(token: int) -> int:
    """Return quality bucket id from a token in the full vocab."""
    if not is_chord_token(token):
        return -1
    chord_id = token - CHORD_TOKEN_OFFSET
    _, q, _ = decode_chord(chord_id)
    return q


def chord_pitch_classes(token: int, tonic: int) -> set[int]:
    """Return the set of absolute pitch classes in a chord.

    The chord token is relative to the tonic; we convert to absolute
    pitch classes (0-11) for comparison with melody notes.
    """
    if not is_chord_token(token):
        return set()
    chord_id = token - CHORD_TOKEN_OFFSET
    root_rel, q, ch_obj = decode_chord(chord_id, scale_pitch=tonic)
    return {n.degree % 12 for n in ch_obj.notes}


def melody_pitch_classes_at_beat(
    melody: list[dict], beat_start: float, beat_end: float,
) -> set[int]:
    """Return pitch classes of melody notes active during [beat_start, beat_end)."""
    pcs = set()
    for note in melody:
        onset = note.get("onset", 0.0)
        offset = note.get("offset", onset + 1.0)
        if onset < beat_end and offset > beat_start:
            pcs.add(note.get("pitch_class", 0) % 12)
    return pcs


# ---------------------------------------------------------------------------
# Metric 1: CTnCTR — Chord Tone to non-Chord Tone Ratio
# ---------------------------------------------------------------------------
def compute_ctnctr(
    melody: list[dict],
    chord_tokens: list[tuple[float, float, int]],  # (onset, offset, token)
    tonic: int,
) -> float:
    """Fraction of melody note-ons that land on chord tones.

    For each chord segment, we count melody note-ons whose pitch class
    matches one of the chord's pitch classes (in absolute space).
    CTnCTR = chord_tones / total_melody_notes. Range: [0, 1].
    """
    # Build a map: beat → chord pitch classes
    chord_map: dict[int, set[int]] = {}
    for onset, offset, token in chord_tokens:
        pcs = chord_pitch_classes(token, tonic)
        for beat in range(int(onset), int(offset)):
            chord_map[beat] = pcs

    chord_tone_notes = 0
    total_notes = 0
    for note in melody:
        total_notes += 1
        pc = note.get("pitch_class", 0) % 12
        beat = int(note.get("onset", 0.0))
        if beat in chord_map and pc in chord_map[beat]:
            chord_tone_notes += 1

    return chord_tone_notes / max(total_notes, 1)


# ---------------------------------------------------------------------------
# Metric 2: PCS — Pitch Class Similarity
# ---------------------------------------------------------------------------
def compute_pcs(
    melody: list[dict],
    chord_tokens: list[tuple[float, float, int]],
    tonic: int,
    window_beats: int = 4,
) -> float:
    """Jaccard similarity between melody and chord pitch class sets.

    We split the song into windows of `window_beats` beats, compute
    the Jaccard index between melody PC set and chord PC set in each
    window, then average. Range: [0, 1].
    """
    total_beats = max(
        int(max(n.get("offset", 0.0) for n in melody)) if melody else 0,
        int(max(c[1] for c in chord_tokens)) if chord_tokens else 0,
    ) + 1

    similarities = []
    for w_start in range(0, total_beats, window_beats):
        w_end = w_start + window_beats

        mel_pcs = set()
        for note in melody:
            onset = note.get("onset", 0.0)
            offset = note.get("offset", onset + 1.0)
            if onset < w_end and offset > w_start:
                mel_pcs.add(note.get("pitch_class", 0) % 12)

        chd_pcs = set()
        for onset, offset, token in chord_tokens:
            if onset < w_end and offset > w_start:
                chd_pcs |= chord_pitch_classes(token, tonic)

        union = len(mel_pcs | chd_pcs)
        if union > 0:
            inter = len(mel_pcs & chd_pcs)
            similarities.append(inter / union)

    return sum(similarities) / max(len(similarities), 1)


# ---------------------------------------------------------------------------
# Metric 3: MCTD — Melody-Chord Tonal Distance
# ---------------------------------------------------------------------------
def compute_mctd(
    melody: list[dict],
    chord_tokens: list[tuple[float, float, int]],
) -> float:
    """Average semitone distance between melody note pitch classes and
    the chord root at each note onset. Lower = more consonant.

    Distance is computed on the circle of 12 pitch classes: min(|a-b|, 12-|a-b|).
    """
    chord_map: dict[int, int] = {}
    for onset, offset, token in chord_tokens:
        root = chord_root(token)
        for beat in range(int(onset), int(offset)):
            chord_map[beat] = root

    total_dist = 0.0
    n = 0
    for note in melody:
        pc = note.get("pitch_class", 0) % 12
        beat = int(note.get("onset", 0.0))
        if beat in chord_map and chord_map[beat] >= 0:
            root = chord_map[beat]
            d = min(abs(pc - root), 12 - abs(pc - root))
            total_dist += d
            n += 1

    return total_dist / max(n, 1)


# ---------------------------------------------------------------------------
# Metric 4: CHE — Chord Histogram Entropy
# ---------------------------------------------------------------------------
def compute_che(chord_tokens: list[tuple[float, float, int]]) -> float:
    """Entropy of the chord quality (type) distribution. Higher = more diverse.

    Uses Shannon entropy: -sum(p_i * log(p_i)) over chord types.
    """
    quality_counts = Counter()
    total_duration = 0.0
    for onset, offset, token in chord_tokens:
        dur = offset - onset
        q = chord_quality(token)
        if q >= 0:
            quality_counts[q] += dur
            total_duration += dur

    if total_duration <= 0:
        return 0.0

    entropy = 0.0
    for count in quality_counts.values():
        p = count / total_duration
        if p > 0:
            entropy -= p * math.log(p)
    return entropy


# ---------------------------------------------------------------------------
# Metric 5: CC — Chord Count
# ---------------------------------------------------------------------------
def compute_cc(chord_tokens: list[tuple[float, float, int]]) -> float:
    """Weighted count of unique chord types (weighted by duration).

    Each unique (root, quality) pair contributes its total duration
    fraction. This gives a continuous measure where CC ≈ number of
    equally-weighted chord types.
    """
    pair_counts = Counter()
    total_duration = 0.0
    for onset, offset, token in chord_tokens:
        dur = offset - onset
        root = chord_root(token)
        q = chord_quality(token)
        if root >= 0 and q >= 0:
            pair_counts[(root, q)] += dur
            total_duration += dur

    if total_duration <= 0:
        return 0.0

    # Effective count: 1 / sum(p_i^2) — inverse Simpson index
    cc = 0.0
    for count in pair_counts.values():
        p = count / total_duration
        cc += p * p
    return 1.0 / max(cc, 1e-10)


# ---------------------------------------------------------------------------
# Metric 6: CTD — Chord Tonal Distance
# ---------------------------------------------------------------------------
def compute_ctd(chord_tokens: list[tuple[float, float, int]]) -> float:
    """Average circle-of-fifths distance between consecutive chord roots.

    Lower = smoother voice leading / more conventional chord changes.
    Distance is measured on the cycle of fifths (0-11 scale):
    d = min(|r1*7 - r2*7| mod 12, 12 - |r1*7 - r2*7| mod 12).
    """
    # Sort chords by onset time
    sorted_chords = sorted(chord_tokens, key=lambda c: c[0])
    roots = [chord_root(t) for _, _, t in sorted_chords if chord_root(t) >= 0]

    if len(roots) < 2:
        return 0.0

    total_dist = 0.0
    n = 0
    for i in range(1, len(roots)):
        r1, r2 = roots[i - 1], roots[i]
        if r1 == r2:
            continue  # same chord, no change
        # Distance on cycle of fifths
        f1 = (r1 * 7) % 12
        f2 = (r2 * 7) % 12
        d = min(abs(f1 - f2), 12 - abs(f1 - f2))
        total_dist += d
        n += 1

    return total_dist / max(n, 1)


# ---------------------------------------------------------------------------
# Extract chord tokens from a token sequence (melody + chord interleaved)
# ---------------------------------------------------------------------------
def extract_chord_segments(
    seq: list[int],
    total_beats: int,
    frames_per_beat: int = 4,
) -> list[tuple[float, float, int]]:
    """Extract (onset_beat, offset_beat, chord_token) from interleaved sequence.

    We group consecutive frames with the same chord token into segments.
    """
    chord_frames = []
    for pos, token in enumerate(seq):
        if is_chord_token(token):
            chord_frames.append(token)

    if not chord_frames:
        return []

    segments = []
    curr_token = chord_frames[0]
    curr_start = 0.0
    for i, token in enumerate(chord_frames):
        if token != curr_token:
            end_beat = i / frames_per_beat
            if end_beat > curr_start:
                segments.append((curr_start, end_beat, curr_token))
            curr_token = token
            curr_start = end_beat
    # Last segment
    end_beat = len(chord_frames) / frames_per_beat
    if end_beat > curr_start:
        segments.append((curr_start, end_beat, curr_token))

    return segments


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    device = pick_device(args.device)
    torch.manual_seed(args.seed)

    temperatures = [float(t.strip()) for t in args.temperatures.split(",")]
    print(f"[std-metrics] temperatures: {temperatures}")

    print("[std-metrics] loading test annotations...")
    all_songs = load_test_annotations()
    songs = list(all_songs.items())[:args.n_songs]
    print(f"[std-metrics] {len(songs)} songs")

    # Load model once
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = ChordGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Ground truth metrics — compute once
    gt_metrics = {k: 0.0 for k in ("ctnctr", "pcs", "mctd", "che", "cc", "ctd")}
    all_results = {}
    n_gt = 0

    for song_id, song in songs:
        tonic = song["tonic"]
        melody = song["melody"]
        harmony_list = song["harmony"]
        num_beats = song["num_beats"]

        try:
            gt_seq = song_to_unrolled_sequence(
                melody, harmony_list, num_beats, tonic_pitch_class=tonic)
        except Exception:
            continue
        gt_segments = extract_chord_segments(gt_seq, num_beats)
        if len(gt_segments) < 2:
            continue
        gt_metrics["ctnctr"] += compute_ctnctr(melody, gt_segments, tonic)
        gt_metrics["pcs"]   += compute_pcs(melody, gt_segments, tonic)
        gt_metrics["mctd"]  += compute_mctd(melody, gt_segments)
        gt_metrics["che"]   += compute_che(gt_segments)
        gt_metrics["cc"]    += compute_cc(gt_segments)
        gt_metrics["ctd"]   += compute_ctd(gt_segments)
        n_gt += 1

    for k in gt_metrics:
        gt_metrics[k] /= max(n_gt, 1)

    print(f"[std-metrics] ground truth computed ({n_gt} songs)")

    # Generated metrics — per temperature
    for T in temperatures:
        top_k = args.top_k if T > 0.01 else None
        label = f"T={T:.1f}" if T >= 0.01 else "T=0 (argmax)"
        print(f"\n[std-metrics] === {label} ===")

        gen_metrics = {k: 0.0 for k in ("ctnctr", "pcs", "mctd", "che", "cc", "ctd")}
        n_ok = 0

        for song_id, song in songs:
            tonic = song["tonic"]
            melody = song["melody"]
            num_beats = song["num_beats"]

            melody_notes = [{
                "onset": n["onset"], "offset": n["offset"],
                "octave": n.get("octave", 0),
                "pitch_class": n.get("pitch_class", 0),
            } for n in melody]
            dummy_harmony = [{
                "onset": 0.0, "offset": float(num_beats),
                "root_pitch_class": tonic,
                "root_position_intervals": [4, 3], "inversion": 0,
            }]
            try:
                input_seq = song_to_unrolled_sequence(
                    melody_notes, dummy_harmony, num_beats,
                    tonic_pitch_class=tonic)
            except Exception:
                continue
            try:
                gen_seq = _harm.generate_melody_conditioned(
                    model, input_seq, device=device,
                    temperature=max(T, 1e-5), top_k=top_k)
            except Exception:
                continue
            gen_segments = extract_chord_segments(gen_seq, num_beats)
            if len(gen_segments) < 2:
                continue
            gen_metrics["ctnctr"] += compute_ctnctr(melody, gen_segments, tonic)
            gen_metrics["pcs"]   += compute_pcs(melody, gen_segments, tonic)
            gen_metrics["mctd"]  += compute_mctd(melody, gen_segments)
            gen_metrics["che"]   += compute_che(gen_segments)
            gen_metrics["cc"]    += compute_cc(gen_segments)
            gen_metrics["ctd"]   += compute_ctd(gen_segments)
            n_ok += 1
            if n_ok % 30 == 0:
                print(f"  {n_ok}/{len(songs)} songs done...")

        for k in gen_metrics:
            gen_metrics[k] /= max(n_ok, 1)
        all_results[label] = gen_metrics

        print(f"  CTnCTR={gen_metrics['ctnctr']:.4f} PCS={gen_metrics['pcs']:.4f} "
              f"MCTD={gen_metrics['mctd']:.4f} CHE={gen_metrics['che']:.4f} "
              f"CC={gen_metrics['cc']:.4f} CTD={gen_metrics['ctd']:.4f}")

    # Final report
    print(f"\n[std-metrics] === Results ({n_gt} songs) ===")
    header = f"  {'Metric':<8} {'GT':>10}" + "".join(f" {l:>10}" for l in all_results)
    print(header)
    print(f"  {'-'*8} {'-'*10}" + " " + " ".join("-"*10 for _ in all_results))
    for k in ("ctnctr", "pcs", "mctd", "che", "cc", "ctd"):
        row = f"  {k.upper():<8} {gt_metrics[k]:>10.4f}"
        for l in all_results:
            row += f" {all_results[l][k]:>10.4f}"
        print(row)

    # Save
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "n_songs": n_gt,
            "ground_truth": gt_metrics,
            "generated": all_results,
        }, f, indent=2)
    print(f"\n[std-metrics] saved to {out_path}")


if __name__ == "__main__":
    main()
