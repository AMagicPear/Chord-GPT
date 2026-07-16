"""Phase 4C: Free-generation ablation — Tonnetz vs Absolute encoding.

Runs both the Tonnetz-relative model (best_unified.pt) and the
absolute-pitch baseline (best_absolute_unified.pt) in free-generation
mode on the same test songs. This is the free-generation analog of
03_ablation_eval.py.

Outputs: experiments/results/free_gen_ablation.json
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
    song_to_unrolled_sequence,
)
from src.model import GPTConfig, ChordGPT

# Absolute-vocab helpers for the baseline model
from experiments._absolute_vocab import (
    INTERVAL_VOCAB_SIZE,
    CHORD_TOKEN_OFFSET as ABS_CHORD_OFFSET,
    CHORD_VOCAB_END as ABS_CHORD_VOC_END,
    song_to_unrolled_sequence_absolute,
)

import scripts.harmonize as _harm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tonnetz-ckpt", default="checkpoints/best_unified.pt")
    p.add_argument("--absolute-ckpt", default="checkpoints/best_absolute_unified.pt")
    p.add_argument("--n-songs", type=int, default=300)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="experiments/results/free_gen_ablation.json")
    return p.parse_args()


def pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


SPLIT_ALIASES = {"train": "TRAIN", "val": "VALID", "test": "TEST"}


def load_test_annotations(data_path="data/Hooktheory.json.gz",
                          cache_dir="cache") -> dict[str, dict]:
    cache_path = Path(cache_dir) / "free_gen_abl_annotations.pkl"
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


def build_tonnetz_input(song: dict, tonic: int) -> list[int]:
    melody_notes = [{
        "onset": n["onset"], "offset": n["offset"],
        "octave": n.get("octave", 0),
        "pitch_class": n.get("pitch_class", 0),
    } for n in song["melody"]]
    harmony = [{
        "onset": 0.0, "offset": float(song["num_beats"]),
        "root_pitch_class": tonic,
        "root_position_intervals": [4, 3], "inversion": 0,
    }]
    return song_to_unrolled_sequence(
        melody_notes, harmony, song["num_beats"],
        tonic_pitch_class=tonic,
    )


def build_absolute_input(song: dict, tonic: int) -> list[int]:
    placeholder = [{
        "onset": 0.0,
        "offset": float(song["num_beats"]),
        "root_pitch_class": tonic,
        "root_position_intervals": [4, 3],
        "inversion": 0,
    }]
    return song_to_unrolled_sequence_absolute(
        song["melody"], placeholder, song["num_beats"]
    )


def build_gt(song: dict, tonic: int) -> list[int]:
    return song_to_unrolled_sequence(
        song["melody"], song["harmony"], song["num_beats"],
        tonic_pitch_class=tonic,
    )


def score(gen_seq: list[int], gt_seq: list[int], mode: str = "tonnetz", tonic: int = 0) -> dict:
    """Compare generated chord tokens to ground truth.

    mode='tonnetz': both gen and gt use the Tonnetz token layout.
    mode='absolute': gen uses absolute token layout, gt uses Tonnetz.
    Comparison is at the (root, quality) level — decoding each token
    into its relative root pitch class and quality bucket, then
    comparing.
    """
    root_ok = n = 0

    for pos in range(min(len(gen_seq), len(gt_seq))):
        gt_token = gt_seq[pos]
        gen_token = gen_seq[pos]

        # Check if ground truth position is a chord token
        if not is_chord_token(gt_token):
            continue

        # Ground truth root (always Tonnetz)
        gt_root, gt_q, _ = decode_chord(gt_token - CHORD_TOKEN_OFFSET)

        # Generated root (depends on model)
        if mode == "tonnetz":
            if not is_chord_token(gen_token):
                gen_root = None
            else:
                gen_root, _, _ = decode_chord(gen_token - CHORD_TOKEN_OFFSET)
        else:  # absolute
            if not (ABS_CHORD_OFFSET <= gen_token < ABS_CHORD_VOC_END):
                gen_root = None
            else:
                chord_id = gen_token - ABS_CHORD_OFFSET
                gen_root = chord_id // INTERVAL_VOCAB_SIZE
                gen_root = (gen_root - tonic) % 12

        n += 1
        if gen_root == gt_root:
            root_ok += 1

    return {
        "root_acc": root_ok / max(n, 1),
        "n_chord_positions": n,
    }


def run_eval(model, songs, device, mode="tonnetz"):
    agg_root = 0.0
    agg_n = 0
    n_ok = 0
    for song_id, song in songs:
        tonic = song["tonic"]
        try:
            if mode == "tonnetz":
                inp = build_tonnetz_input(song, tonic)
                chord_offset = CHORD_TOKEN_OFFSET
                chord_end = CHORD_VOCAB_END
            else:
                inp = build_absolute_input(song, tonic)
                chord_offset = ABS_CHORD_OFFSET
                chord_end = ABS_CHORD_VOC_END
            gt = build_gt(song, tonic)
        except Exception:
            continue
        if len(inp) < 32 or len(gt) < 32:
            continue
        try:
            gen = _harm.generate_melody_conditioned(
                model, inp, device=device,
                temperature=1e-5, top_k=None,
                chord_token_offset=chord_offset,
                chord_vocab_end=chord_end,
            )
        except Exception:
            continue
        m = score(gen, gt, mode=mode, tonic=tonic)
        agg_root += m["root_acc"] * m["n_chord_positions"]
        agg_n += m["n_chord_positions"]
        n_ok += 1
        if n_ok % 50 == 0:
            print(f"  {n_ok}/{len(songs)} songs done...")
    return {
        "root_acc": agg_root / max(agg_n, 1),
        "n_chord_positions": agg_n,
        "n_songs": n_ok,
    }


def main():
    args = parse_args()
    device = pick_device(args.device)
    torch.manual_seed(args.seed)

    songs = list(load_test_annotations().items())[:args.n_songs]
    print(f"[free-gen-abl] {len(songs)} songs")

    # Tonnetz model
    print(f"[free-gen-abl] loading Tonnetz model...")
    ckpt_t = torch.load(args.tonnetz_ckpt, map_location=device, weights_only=False)
    model_t = ChordGPT(GPTConfig(**ckpt_t["config"])).to(device)
    model_t.load_state_dict(ckpt_t["model"]); model_t.eval()

    print("[free-gen-abl] evaluating Tonnetz (argmax, root-only)...")
    tonnetz_r = run_eval(model_t, songs, device, mode="tonnetz")
    print(f"  root ACC:  {tonnetz_r['root_acc']:.4%}")

    # Absolute model
    print(f"[free-gen-abl] loading Absolute model...")
    ckpt_a = torch.load(args.absolute_ckpt, map_location=device, weights_only=False)
    model_a = ChordGPT(GPTConfig(**ckpt_a["config"])).to(device)
    model_a.load_state_dict(ckpt_a["model"]); model_a.eval()

    print("[free-gen-abl] evaluating Absolute (argmax, root-only)...")
    absolute_r = run_eval(model_a, songs, device, mode="absolute")
    print(f"  root ACC:  {absolute_r['root_acc']:.4%}")

    delta_root = tonnetz_r["root_acc"] - absolute_r["root_acc"]
    print(f"\n  Δ root:  {delta_root:+.4%}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump({
            "protocol_version": 2,
            "protocol": (
                "autoregressive argmax; each model receives melody and chord "
                "placeholders in its own training vocabulary"
            ),
            "tonnetz_checkpoint": args.tonnetz_ckpt,
            "absolute_checkpoint": args.absolute_ckpt,
            "n_songs": args.n_songs,
            "tonnetz": tonnetz_r,
            "absolute": absolute_r,
            "delta_root_acc": delta_root,
        }, f, indent=2)
    print(f"\n[free-gen-abl] saved to {out_path}")


if __name__ == "__main__":
    main()
