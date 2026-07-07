"""Phase 1A: Full test-set evaluation on Tonnetz-relative model.

Runs the model on the COMPLETE test set (2723 songs) instead of the
200-song subset we used for the initial sanity check.

Outputs: experiments/results/full_test_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from src.chord_vocab import decode_chord
from src.dataset import build_melody_dataset
from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    CHORD_VOCAB_END,
    is_chord_token,
)
from src.model import GPTConfig, ChordGPT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt")
    p.add_argument("--data-kind", default="unified")
    p.add_argument("--split", default="test")
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="mps")
    p.add_argument("--max-windows-per-song", type=int, default=4,
                   help="Number of random windows to sample per song. "
                        "Trade-off: more = tighter confidence, slower.")
    p.add_argument("--output", default="experiments/results/full_test_eval.json")
    return p.parse_args()


def pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def grade_song_windows(
    model: ChordGPT,
    sequences: list[list[int]],
    block_size: int,
    batch_size: int,
    device: torch.device,
    max_windows: int = 4,
) -> dict[str, float]:
    """Run model on sampled windows from each song, accumulate metrics.

    Returns aggregated metrics over all sampled windows:
      - exact_chord_acc: predicted token == ground-truth token
      - root_acc: predicted root_pitch class matches
      - quality_acc: predicted quality matches (when root matches)
      - root_quality_acc: both root and quality match
      - n_total: total chord positions graded
    """
    import random
    rng = random.Random(0)

    exact = 0
    root_correct = 0
    quality_correct = 0
    root_quality_correct = 0
    n_total = 0

    # Pre-sample windows: (song_idx, start) pairs
    windows = []
    for si, seq in enumerate(sequences):
        if len(seq) <= block_size + 1:
            windows.append((si, 0))
        else:
            n_avail = max_windows
            for start in rng.sample(
                range(0, len(seq) - block_size - 1),
                min(n_avail, max(0, len(seq) - block_size - 1)),
            ):
                windows.append((si, start))

    # Batch evaluation
    for batch_start in range(0, len(windows), batch_size):
        batch_windows = windows[batch_start:batch_start + batch_size]
        actual_batch_size = len(batch_windows)
        x = torch.zeros((actual_batch_size, block_size), dtype=torch.long)
        y = torch.full((actual_batch_size, block_size), -1, dtype=torch.long)

        for bi, (si, start) in enumerate(batch_windows):
            seq = sequences[si]
            xi = seq[start:start + block_size]
            yi = seq[start + 1:start + 1 + block_size]
            xi = xi + [0] * (block_size - len(xi))
            yi = yi + [0] * (block_size - len(yi))
            # Mask melody positions in targets
            from src.melody_parser import is_melody_token
            yi_masked = [t if not is_melody_token(t) else -1 for t in yi]
            x[bi] = torch.tensor(xi, dtype=torch.long)
            y[bi] = torch.tensor(yi_masked, dtype=torch.long)

        x = x.to(device)
        y = y.to(device)
        logits, _ = model(x, y)
        chord_logits = logits[:, :, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END]
        preds = chord_logits.argmax(dim=-1) + CHORD_TOKEN_OFFSET

        for bi in range(actual_batch_size):
            for t in range(block_size):
                target = y[bi, t].item()
                if target < 0 or not is_chord_token(target):
                    continue                # masked or non-chord position
                pred = preds[bi, t].item()
                n_total += 1
                if pred == target:
                    exact += 1
                    root_quality_correct += 1
                p_root, p_q, _ = decode_chord(pred - CHORD_TOKEN_OFFSET)
                t_root, t_q, _ = decode_chord(target - CHORD_TOKEN_OFFSET)
                if p_root == t_root:
                    root_correct += 1
                    if p_q == t_q:
                        quality_correct += 1

    return {
        "exact_chord_acc": exact / max(n_total, 1),
        "root_acc": root_correct / max(n_total, 1),
        "quality_acc": quality_correct / max(n_total, 1),
        "root_quality_acc": root_quality_correct / max(n_total, 1),
        "n_total": n_total,
        "n_songs": len(sequences),
        "n_windows": len(windows),
    }


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    suffix = "_unified" if args.data_kind == "unified" else ""
    ds = build_melody_dataset(
        args.split, include_chord_only=(args.data_kind == "unified"),
        cache_name_suffix=suffix,
    )
    print(f"[full-test-eval] test songs: {len(ds)}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = ChordGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print(f"[full-test-eval] sampling {args.max_windows_per_song} windows/song, "
          f"batch_size={args.batch_size}")
    metrics = grade_song_windows(
        model, ds._sequences, args.block_size, args.batch_size,
        device, max_windows=args.max_windows_per_song,
    )

    print(f"\n[full-test-eval] === Results on {args.split} ({metrics['n_songs']} songs, "
          f"{metrics['n_windows']} windows, {metrics['n_total']} chord positions) ===")
    for k, v in metrics.items():
        if k.startswith("acc"):
            print(f"  {k}: {v:.4%}")
        else:
            print(f"  {k}: {v}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "split": args.split,
            "block_size": args.block_size,
            "batch_size": args.batch_size,
            "max_windows_per_song": args.max_windows_per_song,
            **metrics,
        }, f, indent=2)
    print(f"\n[full-test-eval] saved to {out}")


if __name__ == "__main__":
    main()