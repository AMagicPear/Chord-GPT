"""Generate a chord progression from a trained ChordGPT checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as `python scripts/sample.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

import musicpy
import musicpy.algorithms

from src.chord_vocab import PAD_TOKEN, decode_chord
from src.dataset import build_dataset
from src.model import ChordGPT, GPTConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample from a trained ChordGPT.")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed-tokens", type=int, default=0,
                   help="how many tokens to prime from a random training song (0 = sample from scratch)")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-path", default="data/Hooktheory.json.gz")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--scale", type=int, default=0,
                   help="optional transposition offset for output (Hooktheory is relative-key)")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return p.parse_args()


def pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def chord_token_to_label(token: int, scale_pitch: int) -> str:
    """Render a token as a readable chord name like 'C', 'Am', 'G7'.

    musicpy's chord repr (`chord(notes=[...], interval=[...])`) is too noisy
    for eyeballing a generated progression. We rebuild a musicpy chord and
    re-run its detector to get a short, conventional name.
    """
    if token == PAD_TOKEN:
        return "<pad>"
    root, ch = decode_chord(token, scale_pitch=scale_pitch)
    detected = musicpy.algorithms.detect(ch, show_degree=True, get_chord_type=True)
    if detected.chord_type is not None and detected.root is not None:
        # Detect transposes notes by the tonic; undo that since we already
        # applied root_pitch above. Strip ' major' / ' minor' to get 'Cmaj'.
        name = detected.root + detected.chord_type
        return name.replace(" major", "").replace(" minor", "m")
    return f"<root{root}:{len(ch.notes)} notes>"


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = ChordGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Build the priming tensor.
    ds = None
    if args.seed_tokens > 0:
        ds = build_dataset("train", data_path=args.data_path, cache_dir=args.cache_dir)
        seed_x, _ = ds.get_batch(args.num_samples, max(args.seed_tokens, 2), device=device)
        seed_idx = seed_x[:, : args.seed_tokens].contiguous()
    else:
        # Even without priming we want a varied starting point, not a fixed
        # PAD token. Pull one random chord per sample from the training set.
        if ds is None:
            ds = build_dataset("train", data_path=args.data_path, cache_dir=args.cache_dir)
        starts = torch.tensor(
            [ds._songs[i % len(ds._songs)][0] for i in range(args.num_samples)],
            dtype=torch.long,
            device=device,
        ).unsqueeze(1)
        seed_idx = starts

    torch.manual_seed(0)
    generated = model.generate(
        seed_idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    decoded_samples = []
    seed_lengths = []
    for row in generated.tolist():
        n_seed = seed_idx.shape[1] if seed_idx.shape[0] > 0 else 0
        seed_lengths.append(n_seed)
        decoded_samples.append([chord_token_to_label(t, args.scale) for t in row])

    if args.json:
        print(json.dumps(
            {"seed_tokens_per_sample": seed_lengths, "progressions": decoded_samples},
            indent=2, ensure_ascii=False,
        ))
    else:
        for i, progression in enumerate(decoded_samples):
            n_seed = seed_lengths[i]
            if n_seed > 0:
                seed_part = progression[:n_seed]
                gen_part = progression[n_seed:]
                print(f"\n=== sample {i + 1} ===  "
                      f"({n_seed} seed + {len(gen_part)} generated)")
                print(f"  seed : {' → '.join(seed_part)}")
                print(f"  model: {' → '.join(gen_part) if gen_part else '(none)'}")
            else:
                print(f"\n=== sample {i + 1} ===  "
                      f"({len(progression)} generated, no seed)")
                print("  model: " + " → ".join(progression))


if __name__ == "__main__":
    main()