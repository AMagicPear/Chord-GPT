"""Phase 2A: Key detection accuracy on Hooktheory test split.

At inference time Chord-GPT detects the user's melody key, transposes the
melody into tonic-relative space, generates relative chords, then adds the
key back for MIDI output. This script evaluates that key-detection step
against Hooktheory's annotated tonic on the full test split.

Metrics:
  - tonic_acc_any: exact tonic pitch-class accuracy when detecting major/minor
  - tonic_acc_major_only: exact tonic pitch-class accuracy when forcing major
  - relative_major_minor_acc_any: detects either annotated tonic or relative
    major/minor tonic (useful because major/minor mode annotations can differ)
  - mean_correlation
  - error histogram by semitone distance

Outputs: experiments/results/key_detection_eval.json
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.key_detector import detect_key, key_to_str


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/Hooktheory.json.gz")
    p.add_argument("--split", default="TEST")
    p.add_argument("--output", default="experiments/results/key_detection_eval.json")
    return p.parse_args()


def iter_test_songs(path: str, split: str):
    with gzip.open(path, "rt") as fh:
        data = json.load(fh)
    for song_id, payload in data.items():
        if payload.get("split") != split:
            continue
        annot = payload.get("annotations", {})
        melody = annot.get("melody") or []
        keys = annot.get("keys") or []
        if not melody or not keys:
            continue
        tonic = int(keys[0]["tonic_pitch_class"]) % 12
        mode = keys[0].get("mode", "unknown")
        pitches = []
        durations = []
        for note in melody:
            pc = int(note.get("pitch_class", 0)) % 12
            octave = int(note.get("octave", 0))
            onset = float(note.get("onset", 0.0))
            offset = float(note.get("offset", onset + 0.25))
            pitches.append(60 + octave * 12 + pc)
            durations.append(max(offset - onset, 1e-3))
        yield song_id, tonic, mode, pitches, durations


def semitone_distance(a: int, b: int) -> int:
    return min((a - b) % 12, (b - a) % 12)


def mode_relative_ok(pred_tonic: int, true_tonic: int) -> bool:
    """Accept relative major/minor ambiguity: same tonic or +/-3 semitones.

    In common-practice terms, A minor and C major share a key signature.
    Hooktheory mode labels may vary, and melody-only K-S can prefer the
    relative major/minor.
    """
    return pred_tonic in {true_tonic, (true_tonic + 3) % 12, (true_tonic - 3) % 12}


def main():
    args = parse_args()

    total = 0
    any_correct = 0
    major_correct = 0
    rel_ok_any = 0
    rel_ok_major = 0
    corr_any = []
    corr_major = []
    dist_any = Counter()
    dist_major = Counter()
    confusion_any = Counter()
    worst = []

    for song_id, tonic, mode, pitches, durations in iter_test_songs(args.data, args.split):
        pred_any, pred_mode, c_any = detect_key(pitches, durations, prefer="any")
        pred_major, _, c_major = detect_key(pitches, durations, prefer="major")
        total += 1
        if pred_any == tonic:
            any_correct += 1
        if pred_major == tonic:
            major_correct += 1
        if mode_relative_ok(pred_any, tonic):
            rel_ok_any += 1
        if mode_relative_ok(pred_major, tonic):
            rel_ok_major += 1
        da = semitone_distance(pred_any, tonic)
        dm = semitone_distance(pred_major, tonic)
        dist_any[da] += 1
        dist_major[dm] += 1
        corr_any.append(c_any)
        corr_major.append(c_major)
        confusion_any[(tonic, pred_any)] += 1
        if da > 0:
            worst.append({
                "song_id": song_id,
                "annotated_tonic": tonic,
                "predicted_tonic": pred_any,
                "predicted_mode": pred_mode,
                "correlation": c_any,
                "distance": da,
                "annotated_key": key_to_str(tonic, "major", use_flats=True),
                "predicted_key": key_to_str(pred_any, pred_mode, use_flats=True),
            })

    worst.sort(key=lambda x: (x["distance"], -x["correlation"]), reverse=True)

    results = {
        "split": args.split,
        "n_songs": total,
        "tonic_acc_any": any_correct / max(total, 1),
        "tonic_acc_major_only": major_correct / max(total, 1),
        "relative_major_minor_acc_any": rel_ok_any / max(total, 1),
        "relative_major_minor_acc_major_only": rel_ok_major / max(total, 1),
        "mean_correlation_any": sum(corr_any) / max(len(corr_any), 1),
        "mean_correlation_major_only": sum(corr_major) / max(len(corr_major), 1),
        "distance_hist_any": dict(sorted(dist_any.items())),
        "distance_hist_major_only": dict(sorted(dist_major.items())),
        "top_confusions_any": [
            {"true": k[0], "pred": k[1], "count": v}
            for k, v in confusion_any.most_common(20)
        ],
        "worst_examples": worst[:25],
    }

    print(f"[key-eval] songs: {total}")
    print(f"  tonic_acc_any: {results['tonic_acc_any']:.4f}")
    print(f"  tonic_acc_major_only: {results['tonic_acc_major_only']:.4f}")
    print(f"  relative_major_minor_acc_any: {results['relative_major_minor_acc_any']:.4f}")
    print(f"  relative_major_minor_acc_major_only: {results['relative_major_minor_acc_major_only']:.4f}")
    print(f"  mean_correlation_any: {results['mean_correlation_any']:.4f}")
    print(f"  distance_hist_any: {results['distance_hist_any']}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[key-eval] saved to {out}")


if __name__ == "__main__":
    main()
