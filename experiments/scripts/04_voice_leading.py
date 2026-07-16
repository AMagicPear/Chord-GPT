"""Phase 1C: Voice leading / harmonic smoothness metrics.

This is the key testable prediction of the Tonnetz hypothesis: a model
trained with Tonnetz encoding should produce progressions with SMOOTHER
harmonic transitions (smaller Tonnetz distance between consecutive
chords) than a model trained with chromatic-pitch encoding.

We measure:
  1. Mean Tonnetz distance between consecutive chords (lower = smoother)
  2. Mean root motion in semitones (lower = smoother)
  3. Mean chord-type continuity (same quality in a row?)
  4. Tonnetz distance distribution: median, p25, p75

For the Tonnetz-trained model, the model's output IS in Tonnetz space,
so we compute Tonnetz distance directly from the predicted chord tokens.
For comparison with an absolute model, we'd need to convert predicted
absolute chord tokens back to Tonnetz space (more complex).

Outputs:
  experiments/results/voice_leading_tonnetz.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from src.key_detector import detect_key
from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    CHORD_VOCAB_END,
    is_chord_token,
    song_to_unrolled_sequence,
    BAR_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    MEL_REST,
)
from src.tonnetz import tonnetz_untoken
from src.chord_vocab import decode_chord, chord_label
from src.dataset import build_melody_dataset
from src.model import GPTConfig, ChordGPT


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt")
    p.add_argument("--split", default="test")
    p.add_argument("--data-kind", default="unified")
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--n-windows", type=int, default=200,
                   help="Number of random windows to evaluate")
    p.add_argument("--window-len", type=int, default=64,
                   help="Length of each window in frames (1 bar = 16 frames)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-prefix", default="experiments/results/voice_leading")
    p.add_argument("--mode", choices=["ground_truth", "model_generated", "both"],
                   default="both")
    p.add_argument("--batch-size", type=int, default=128,
                   help="Batch size for teacher-forced parallel scoring.")
    p.add_argument("--compile", action="store_true",
                   help="Wrap model with torch.compile for speed.")
    return p.parse_args()


def pick_device(arg):
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def tonnetz_distance(token_a: int, token_b: int) -> float:
    """Euclidean distance between two Tonnetz chord positions.

    Uses only F and C axes (quality is separate — comparing different
    qualities in Tonnetz space is meaningful only when the chord is
    related by smooth voice leading).
    """
    if token_a < 0 or token_b < 0:
        return float("nan")
    Fa, Ca, _ = tonnetz_untoken(token_a)
    Fb, Cb, _ = tonnetz_untoken(token_b)
    return ((Fa - Fb) ** 2 + (Ca - Cb) ** 2) ** 0.5


def root_distance_semitones(token_a: int, token_b: int) -> int:
    """Semitone distance between chord roots (wraps mod 12)."""
    if token_a < 0 or token_b < 0:
        return -1
    ra = decode_chord(token_a)[0]
    rb = decode_chord(token_b)[0]
    return min((ra - rb) % 12, (rb - ra) % 12)


def compute_metrics_on_chord_sequence(chord_tokens: list[int]) -> dict:
    """Given a list of Tonnetz chord tokens (no offsets), compute metrics.

    Skips rests / invalid tokens; pads to per-bar resolution.

    Reports metrics both for ALL adjacent frame pairs AND for only the
    chord-change pairs (where the chord actually changes between frames).
    """
    if len(chord_tokens) < 2:
        return {}

    # Filter to just chord tokens (skip None, rests)
    chords = [t for t in chord_tokens if t is not None and t >= 0]
    if len(chords) < 2:
        return {}

    # Per-frame distances (includes held-chord frames)
    all_tonnetz_dists = []
    all_semitone_dists = []
    change_tonnetz_dists = []
    change_semitone_dists = []
    quality_matches = 0
    same_root = 0
    n_pairs = 0
    n_changes = 0

    for i in range(len(chords) - 1):
        a, b = chords[i], chords[i + 1]
        if a < 0 or b < 0:
            continue
        td = tonnetz_distance(a, b)
        sd = root_distance_semitones(a, b)
        if not (td != td):                # not NaN
            all_tonnetz_dists.append(td)
        if sd >= 0:
            all_semitone_dists.append(sd)
        n_pairs += 1
        if a != b:                        # chord actually changed
            n_changes += 1
            if not (td != td):
                change_tonnetz_dists.append(td)
            if sd >= 0:
                change_semitone_dists.append(sd)
        Fa, Ca, Qa = tonnetz_untoken(a)
        Fb, Cb, Qb = tonnetz_untoken(b)
        if Qa == Qb:
            quality_matches += 1
        if Fa == Fb and Ca == Cb:
            same_root += 1

    if not all_tonnetz_dists:
        return {}

    def stats(dists):
        if not dists:
            return {"mean": None, "median": None, "n": 0}
        s = sorted(dists)
        return {
            "mean": sum(s) / len(s),
            "median": s[len(s) // 2],
            "p25": s[len(s) // 4],
            "p75": s[3 * len(s) // 4],
            "min": min(s),
            "max": max(s),
            "n": len(s),
        }

    all_stats = stats(all_tonnetz_dists)
    change_stats = stats(change_tonnetz_dists)
    semi_all = stats(all_semitone_dists)
    semi_change = stats(change_semitone_dists)

    return {
        "n_chord_tokens": len(chords),
        "n_pairs": n_pairs,
        "n_chord_changes": n_changes,
        "fraction_chord_change": n_changes / n_pairs,
        # All pairs (mostly held chords = 0 distance)
        "all_pairs_tonnetz": all_stats,
        "all_pairs_semitone": semi_all,
        # Only chord-change pairs
        "change_pairs_tonnetz": change_stats,
        "change_pairs_semitone": semi_change,
        "fraction_same_quality": quality_matches / n_pairs,
        "fraction_same_position": same_root / n_pairs,
    }


def extract_chord_tokens_from_sequence(seq: list[int]) -> list[int]:
    """Extract chord tokens (without offset) from a model's training sequence.

    Skips BOS, EOS, BAR, MEL_REST.
    Returns raw Tonnetz token values (>= 0) or None for non-chord positions.
    """
    out = []
    for t in seq:
        if t in (BOS_TOKEN, EOS_TOKEN, BAR_TOKEN, MEL_REST):
            out.append(None)
        elif is_chord_token(t):
            out.append(t - CHORD_TOKEN_OFFSET)
        else:
            out.append(None)  # melody or other
    return out


@torch.no_grad()
def predict_chords_batched(
    model, sequences: list[list[int]], device, batch_size: int = 64,
    compile_model: bool = False,
):
    """Batched teacher-forced parallel scoring.

    Instead of the slow per-frame autoregressive loop, we feed each
    sequence as one forward pass (block_size padded), then take the
    argmax over the chord-vocab slice at every chord position in O(1).

    Returns list of predicted chord-token values (raw Tonnetz ids, no
    CHORD_TOKEN_OFFSET) at each chord position, with None for non-chord
    positions, matching the input layout.
    """
    block_size = model.config.block_size
    if compile_model:
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except Exception as e:
            print(f"[voice-leading] torch.compile skipped: {e}")

    # Pad all sequences to block_size
    padded = []
    masks = []                   # True at chord positions
    for seq in sequences:
        s = list(seq)
        if len(s) > block_size:
            s = s[-block_size:]
        is_chord = [is_chord_token(t) for t in s]
        s = s + [0] * (block_size - len(s))
        is_chord = is_chord + [False] * (block_size - len(is_chord))
        padded.append(s)
        masks.append(is_chord)

    outputs: list[list[int | None]] = []
    for bi in range(0, len(padded), batch_size):
        batch = padded[bi:bi + batch_size]
        bmsk = masks[bi:bi + batch_size]
        x = torch.tensor(batch, dtype=torch.long, device=device)
        logits, _ = model(x)
        # Restrict to chord vocab slice
        chord_logits = logits[:, :, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END]
        preds = chord_logits.argmax(dim=-1)  # (B, T)
        for b in range(len(batch)):
            row: list[int | None] = []
            for t in range(block_size):
                if bmsk[b][t]:
                    row.append(int(preds[b, t].item()))
                else:
                    row.append(None)
            outputs.append(row)
    return outputs


def main():
    args = parse_args()
    device = pick_device(args.device)

    suffix = "_unified" if args.data_kind == "unified" else ""
    test_ds = build_melody_dataset(
        args.split, include_chord_only=(args.data_kind == "unified"),
        cache_name_suffix=suffix,
    )
    print(f"[voice-leading] test songs: {len(test_ds)}")

    import random
    rng = random.Random(args.seed)
    sample_indices = rng.sample(range(len(test_ds._sequences)), min(args.n_windows, len(test_ds)))

    # Build matched windows once so GT and generated metrics use identical spans.
    windows: list[list[int]] = []
    for si in sample_indices:
        seq = test_ds._sequences[si]
        if len(seq) <= args.window_len:
            windows.append(seq)
        else:
            start = rng.randint(0, len(seq) - args.window_len)
            if start > 0 and is_chord_token(seq[start]):
                start -= 1
            windows.append(seq[start:start + args.window_len])

    # 1) Ground-truth metrics
    gt_metrics_all = []
    if args.mode in ("ground_truth", "both"):
        for window in windows:
            chord_tokens = extract_chord_tokens_from_sequence(window)
            m = compute_metrics_on_chord_sequence(chord_tokens)
            if m:
                gt_metrics_all.append(m)

    # 2) Model-generated metrics
    gen_metrics_all = []
    if args.mode in ("model_generated", "both"):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        config = GPTConfig(**ckpt["config"])
        model = ChordGPT(config).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        from scripts.harmonize import generate_melody_conditioned
        from src.chord_vocab import encode_chord

        placeholder = encode_chord({
            "root_pitch_class": 0,
            "root_position_intervals": [4, 3],
        }, tonic_pitch_class=0) + CHORD_TOKEN_OFFSET
        for window in windows:
            input_window = [
                placeholder if is_chord_token(token) else token
                for token in window
            ]
            generated = generate_melody_conditioned(
                model,
                input_window,
                device=device,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            predicted = extract_chord_tokens_from_sequence(generated)
            m = compute_metrics_on_chord_sequence(predicted)
            if m:
                gen_metrics_all.append(m)

    # Aggregate
    def aggregate(metrics_list, label):
        if not metrics_list:
            print(f"  {label}: no data")
            return {}
        keys = list(metrics_list[0].keys())
        agg = {"n_songs": len(metrics_list)}
        for k in keys:
            v = metrics_list[0][k]
            if isinstance(v, dict):
                # For nested dicts (e.g. all_pairs_tonnetz), average each
                # numeric sub-field across all songs.
                sub_keys = [sk for sk in v.keys() if isinstance(v[sk], (int, float))]
                agg[k] = {}
                for sk in sub_keys:
                    vals = []
                    for m in metrics_list:
                        if sk in m[k] and m[k][sk] is not None:
                            vals.append(m[k][sk])
                    agg[k][sk] = (sum(vals) / len(vals)) if vals else None
            elif isinstance(v, (int, float)):
                agg[k] = sum(m[k] for m in metrics_list) / len(metrics_list)
        return agg

    gt_agg = aggregate(gt_metrics_all, "ground_truth")
    gen_agg = aggregate(gen_metrics_all, "model_generated")

    print("\n[voice-leading] === Ground truth (Hooktheory test set) ===")
    for k, v in gt_agg.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    print(f"\n[voice-leading] === Model generated (temp={args.temperature}) ===")
    for k, v in gen_agg.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    out = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "n_windows": args.n_windows,
        "temperature": args.temperature,
        "ground_truth": gt_agg,
        "model_generated": gen_agg,
    }
    out_path = Path(f"{args.output_prefix}_tonnetz.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[voice-leading] saved to {out_path}")


if __name__ == "__main__":
    main()
