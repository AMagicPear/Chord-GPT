"""Generate a chord progression from a trained ChordGPT checkpoint."""

from __future__ import annotations

import argparse
import json
import random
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

# Each sample is primed with 1..MIN_SEED..MAX_SEED chords drawn from a random
# training song; the variety is what makes the generated set interesting.
MIN_SEED_TOKENS = 1
MAX_SEED_TOKENS = 4


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample from a trained ChordGPT.")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=20)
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

    # Build a per-sample priming tensor. Each sample gets a random-length
    # slice from a random training song, so the generated set covers a
    # range of starting contexts without the user having to think about it.
    ds = build_dataset("train", data_path=args.data_path, cache_dir=args.cache_dir)
    seed_rows: list[list[int]] = []
    seed_lengths: list[int] = []
    for _ in range(args.num_samples):
        song = random.choice(ds._songs)
        n_seed = random.randint(MIN_SEED_TOKENS, min(MAX_SEED_TOKENS, len(song)))
        seed_rows.append(song[:n_seed])
        seed_lengths.append(n_seed)
    # Pad shorter seeds with PAD so the batch has a uniform width that the
    # model's generate() can index into cleanly.
    max_seed = max(seed_lengths)
    padded = [row + [PAD_TOKEN] * (max_seed - len(row)) for row in seed_rows]
    seed_idx = torch.tensor(padded, dtype=torch.long, device=device)

    torch.manual_seed(0)
    generated = model.generate(
        seed_idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    decoded_samples = [
        [chord_token_to_label(t, args.scale) for t in row]
        for row in generated.tolist()
    ]

    if args.json:
        print(json.dumps(
            {"seed_tokens_per_sample": seed_lengths, "progressions": decoded_samples},
            indent=2, ensure_ascii=False,
        ))
    else:
        for i, progression in enumerate(decoded_samples):
            n_seed = seed_lengths[i]
            seed_part = progression[:n_seed]
            # Skip the entire padded seed region (max_seed wide) so PAD
            # tokens inserted to align shorter seeds don't leak into the
            # generated output.
            gen_part = progression[max_seed:]
            print(f"\n=== sample {i + 1} ===  "
                  f"({n_seed} seed + {len(gen_part)} generated)")
            print(f"  seed : {' → '.join(seed_part)}")
            print(f"  model: {' → '.join(gen_part) if gen_part else '(none)'}")


if __name__ == "__main__":
    main()