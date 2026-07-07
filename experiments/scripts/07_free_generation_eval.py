"""Phase 4A: Free-generation evaluation on the test set.

Unlike the teacher-forcing eval in 01_full_test_eval.py, this script
runs the model in TRUE AUTOREGRESSIVE mode — it gives the model only
the melody (with dummy I-chord placeholders at chord positions) and
lets it generate the entire chord progression. Generated chord tokens
are then compared against the ground-truth annotations at every chord
position. This is the same protocol used by AutoHarmonizer (Wu et al.
2023) and the standard in prior work.

Two temperature settings are evaluated:
  - argmax (temperature → 0): deterministic "best guess"
  - temperature=1.0, top_k=40: stochastic, same as the inference CLI

Outputs: experiments/results/free_generation_eval.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from src.chord_vocab import decode_chord
from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    CHORD_VOCAB_END,
    is_chord_token,
    is_melody_token,
    song_to_unrolled_sequence,
    frames_per_bar_for_meter,
)
from src.model import GPTConfig, ChordGPT

# Import the autoregressive generation function from harmonize.py
import scripts.harmonize as _harm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt")
    p.add_argument("--n-songs", type=int, default=500,
                   help="Number of test songs to evaluate (0 = all)")
    p.add_argument("--temperatures", default="0.0,0.3,1.0",
                   help="Comma-separated temperatures (0.0 = argmax)")
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="experiments/results/free_generation_eval.json")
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


def load_test_annotations(
    data_path: str = "data/Hooktheory.json.gz",
    cache_dir: str = "cache",
) -> dict[str, dict]:
    """Load test-set songs with melody + harmony + tonic + num_beats."""
    cache_path = Path(cache_dir) / "free_gen_test_annotations.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as fh:
            return pickle.load(fh)

    out: dict[str, dict] = {}
    with gzip.open(data_path, "rt") as fh:
        data = json.load(fh)
    wanted = SPLIT_ALIASES["test"]
    for song_id, payload in data.items():
        if payload.get("split") != wanted:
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
# Build input sequence for generation (melody + dummy I chord)
# ---------------------------------------------------------------------------
def build_input_for_generation(song: dict, tonic: int) -> list[int]:
    """Build the token sequence for generation: melody + dummy chord placeholders.

    The dummy chord covers the whole song; chord positions will be
    overwritten by the model during autoregressive generation.
    """
    melody = song["melody"]
    num_beats = song["num_beats"]
    total_beats = num_beats

    # Build melody notes (ABSOLUTE pitch class — the align_song_to_frames
    # function handles the relative conversion).
    melody_notes = []
    for note in melody:
        melody_notes.append({
            "onset": note["onset"],
            "offset": note["offset"],
            "octave": note.get("octave", 0),
            "pitch_class": note.get("pitch_class", 0),
        })

    # Placeholder harmony: I chord covering the whole song.
    harmony = [{
        "onset": 0.0,
        "offset": float(total_beats),
        "root_pitch_class": tonic,
        "root_position_intervals": [4, 3],
        "inversion": 0,
    }]

    return song_to_unrolled_sequence(
        melody_notes, harmony, total_beats,
        tonic_pitch_class=tonic,
    )


def build_ground_truth_sequence(song: dict, tonic: int) -> list[int]:
    """Build the ground-truth token sequence using the actual chord annotations."""
    return song_to_unrolled_sequence(
        song["melody"], song["harmony"], song["num_beats"],
        tonic_pitch_class=tonic,
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_generation(
    generated_seq: list[int],
    ground_truth_seq: list[int],
) -> dict[str, float]:
    """Compare generated chord tokens to ground truth at chord positions.

    The two sequences MUST have the same length and the same melody
    positions (chord positions are interleaved between melody tokens).
    We compare only at chord positions.
    """
    exact = 0
    root_correct = 0
    quality_correct = 0
    root_quality_correct = 0
    n_total = 0

    for pos in range(min(len(generated_seq), len(ground_truth_seq))):
        gen_token = generated_seq[pos]
        gt_token = ground_truth_seq[pos]

        # Only grade chord positions (both must be chord tokens)
        if not is_chord_token(gen_token) or not is_chord_token(gt_token):
            continue

        n_total += 1
        if gen_token == gt_token:
            exact += 1
            root_quality_correct += 1

        gen_id = gen_token - CHORD_TOKEN_OFFSET
        gt_id = gt_token - CHORD_TOKEN_OFFSET
        gen_root, gen_q, _ = decode_chord(gen_id)
        gt_root, gt_q, _ = decode_chord(gt_id)

        if gen_root == gt_root:
            root_correct += 1
            if gen_q == gt_q:
                quality_correct += 1

    return {
        "exact_chord_acc": exact / max(n_total, 1),
        "root_acc": root_correct / max(n_total, 1),
        "n_chord_positions": n_total,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    device = pick_device(args.device)
    torch.manual_seed(args.seed)

    print("[free-gen-eval] loading test annotations...")
    all_songs = load_test_annotations()
    songs = list(all_songs.items())
    if args.n_songs > 0:
        songs = songs[:args.n_songs]
    print(f"[free-gen-eval] {len(songs)} songs to evaluate")

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = ChordGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Eval at requested temperatures
    temperatures = [float(t.strip()) for t in args.temperatures.split(",")]
    settings = []
    for T in temperatures:
        if T < 0.01:
            settings.append({"name": f"T=0.0", "temperature": 1e-5, "top_k": None})
        else:
            settings.append({"name": f"T={T:.1f}_k40", "temperature": T, "top_k": 40})

    results = {}
    for setting in settings:
        print(f"\n[free-gen-eval] === {setting['name']} ===")

        agg_exact = 0.0
        agg_root = 0.0
        agg_n = 0
        n_ok = 0
        n_skip = 0

        for song_id, song in songs:
            tonic = song["tonic"]

            # Build input (melody + dummy) and ground-truth sequences
            try:
                input_seq = build_input_for_generation(song, tonic)
                gt_seq = build_ground_truth_sequence(song, tonic)
            except Exception as e:
                n_skip += 1
                continue

            if len(input_seq) < 32 or len(gt_seq) < 32:
                n_skip += 1
                continue

            # Autoregressive generation
            try:
                gen_seq = _harm.generate_melody_conditioned(
                    model, input_seq, device=device,
                    temperature=setting["temperature"],
                    top_k=setting["top_k"],
                )
            except Exception as e:
                n_skip += 1
                continue

            # Score
            metrics = score_generation(gen_seq, gt_seq)
            agg_exact += metrics["exact_chord_acc"] * metrics["n_chord_positions"]
            agg_root += metrics["root_acc"] * metrics["n_chord_positions"]
            agg_n += metrics["n_chord_positions"]
            n_ok += 1

            if n_ok % 50 == 0:
                print(f"  {n_ok}/{len(songs)} songs done...")

        results[setting["name"]] = {
            "exact_chord_acc": agg_exact / max(agg_n, 1),
            "root_acc": agg_root / max(agg_n, 1),
            "n_chord_positions": agg_n,
            "n_songs": n_ok,
            "n_skip": n_skip,
        }
        print(f"  exact ACC: {results[setting['name']]['exact_chord_acc']:.4%}")
        print(f"  root ACC:  {results[setting['name']]['root_acc']:.4%}")
        print(f"  songs: {n_ok} ok, {n_skip} skipped")

    # Save
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "n_songs_total": len(songs),
            "results": results,
        }, f, indent=2)
    print(f"\n[free-gen-eval] saved to {out_path}")


if __name__ == "__main__":
    main()
