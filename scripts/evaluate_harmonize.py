"""Evaluate a melody-conditioned ChordGPT on a held-out split.

Reports frame-level chord accuracy (ACC) — fraction of frames where the
predicted chord token matches the ground-truth chord token at the same
position. Skips melody positions (they're always graded as exact-match
trivially, and the model wasn't trained to predict them).

Usage:
    python scripts/evaluate_harmonize.py --split test --num-batches 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    is_chord_token,
)
from src.dataset import build_melody_dataset
from src.model import ChordGPT, GPTConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate melody-conditioned chord generation accuracy."
    )
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt")
    p.add_argument("--split", default="test")
    p.add_argument("--num-batches", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--block-size", type=int, default=0,
                   help="0 = use checkpoint's block_size")
    p.add_argument("--device", default="auto")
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
def frame_accuracy(
    model: ChordGPT,
    dataset,
    *,
    num_batches: int,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[float, float]:
    """Compute (mean_loss, accuracy) over `num_batches` from `dataset`.

    Accuracy is computed only at chord positions; we compare the model's
    argmax prediction to the ground-truth chord at each position.
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_chord_positions = 0
    for _ in range(num_batches):
        x, y = dataset.get_batch(
            batch_size, block_size, device=device, mask_melody=True
        )
        logits, loss = model(x, y)
        total_loss += loss.item()
        # Predictions
        preds = logits.argmax(dim=-1)
        # Build a mask for chord positions: target is a chord token AND not -1
        # (the dataset pre-masks melody tokens to -1, so non-(-1) positions
        # are exactly the chord positions)
        graded = (y != -1)
        chord_y = y.clone()
        # Compare predictions to ground truth at graded (chord) positions
        # Shift: y[i] is the target for input position i; preds[i] is the
        # model's prediction FOR that target. So compare preds and y directly.
        correct = (preds == chord_y) & graded
        total_correct += correct.sum().item()
        total_chord_positions += graded.sum().item()
    model.train()
    mean_loss = total_loss / num_batches
    acc = total_correct / max(1, total_chord_positions)
    return mean_loss, acc


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = ChordGPT(config).to(device)
    model.load_state_dict(ckpt["model"])

    if args.block_size <= 0:
        args.block_size = config.block_size
    print(f"[eval] checkpoint: {args.checkpoint} (step {ckpt['step']})")
    print(f"[eval] model: n_layer={config.n_layer} n_head={config.n_head} "
          f"n_embd={config.n_embd} block_size={config.block_size}")
    print(f"[eval] split: {args.split}, num_batches: {args.num_batches}")

    ds = build_melody_dataset(args.split)
    print(f"[eval] {len(ds)} songs tokenised")

    loss, acc = frame_accuracy(
        model, ds,
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        block_size=args.block_size,
        device=device,
    )

    print()
    print(f"[eval] {args.split} loss      = {loss:.4f}")
    print(f"[eval] {args.split} accuracy = {acc * 100:.2f}%")
    print(f"[eval] interpretation: {acc * 100:.1f}% of chord positions had "
          f"argmax = ground truth")


if __name__ == "__main__":
    main()