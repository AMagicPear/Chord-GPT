"""Evaluate a trained ChordGPT checkpoint.

Two modes:
  --mode lm         Loss, perplexity, and qualitative chord progressions
                    (uses the plain token dataset, no melody masking).
  --mode harmonize  Frame-level chord accuracy on melody-conditioned data
                    (uses build_melody_dataset with masked melody tokens).

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/best_unified.pt
    python scripts/evaluate.py --mode harmonize --split test
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

import musicpy
import musicpy.algorithms

from src.chord_vocab import PAD_TOKEN, decode_chord
from src.dataset import build_dataset, build_melody_dataset
from src.melody_parser import CHORD_TOKEN_OFFSET, is_chord_token
from src.model import ChordGPT, GPTConfig


# ---------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a ChordGPT checkpoint.")
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt")
    p.add_argument("--split", default="test")
    p.add_argument("--num-batches", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=0,
                   help="0 = use checkpoint's block_size")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-path", default="data/Hooktheory.json.gz")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--mode", choices=("lm", "harmonize"), default="lm",
                   help="lm=loss/ppl on plain data; harmonize=frame acc on melody data")

    # lm-mode specific
    p.add_argument("--show-samples", type=int, default=4,
                   help="[lm mode] number of generated progressions to print")
    p.add_argument("--sample-length", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=20)

    return p.parse_args()


def pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------
#  LM mode (loss / perplexity)
# ---------------------------------------------------------------

@torch.no_grad()
def evaluate_loss(
    model: ChordGPT,
    dataset,
    *,
    num_batches: int,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    for _ in range(num_batches):
        x, y = dataset.get_batch(batch_size, block_size, device=device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    mean_loss = sum(losses) / len(losses)
    return mean_loss, math.exp(mean_loss)


def chord_token_to_label(token: int) -> str:
    if token == PAD_TOKEN:
        return "<pad>"
    root, ch = decode_chord(token)
    detected = musicpy.algorithms.detect(ch, show_degree=True, get_chord_type=True)
    if detected.chord_type is not None and detected.root is not None:
        name = detected.root + detected.chord_type
        return name.replace(" major", "").replace(" minor", "m")
    return f"<root{root}:{len(ch.notes)}>"


def run_lm_eval(args: argparse.Namespace, model: ChordGPT, ckpt: dict, device: torch.device) -> None:
    block_size = ckpt["config"]["block_size"] if args.block_size <= 0 else args.block_size
    ds = build_dataset(args.split, data_path=args.data_path, cache_dir=args.cache_dir)
    print(f"[eval] {len(ds)} songs tokenised")

    loss, perplexity = evaluate_loss(
        model, ds,
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        block_size=block_size,
        device=device,
    )
    print(f"\n[eval] {args.split} loss      = {loss:.4f}")
    print(f"[eval] {args.split} perplexity = {perplexity:.2f}")

    if args.show_samples > 0:
        print(f"\n[eval] {args.show_samples} generated progressions "
              f"(temperature={args.temperature}, top_k={args.top_k}):")
        starts = torch.tensor(
            [ds._songs[i % len(ds._songs)][0] for i in range(args.show_samples)],
            dtype=torch.long, device=device,
        ).unsqueeze(1)
        torch.manual_seed(0)
        generated = model.generate(
            starts,
            max_new_tokens=args.sample_length,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        for i, row in enumerate(generated.tolist()):
            progression = [chord_token_to_label(t) for t in row]
            print(f"  sample {i + 1}: " + " → ".join(progression))


# ---------------------------------------------------------------
#  Harmonize mode (frame-level chord accuracy)
# ---------------------------------------------------------------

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
        preds = logits.argmax(dim=-1)
        graded = (y != -1)
        chord_y = y.clone()
        correct = (preds == chord_y) & graded
        total_correct += correct.sum().item()
        total_chord_positions += graded.sum().item()
    model.train()
    mean_loss = total_loss / num_batches
    acc = total_correct / max(1, total_chord_positions)
    return mean_loss, acc


def run_harmonize_eval(args: argparse.Namespace, model: ChordGPT, ckpt: dict, device: torch.device) -> None:
    block_size = ckpt["config"]["block_size"] if args.block_size <= 0 else args.block_size
    ds = build_melody_dataset(args.split)
    print(f"[eval] {len(ds)} songs tokenised")

    loss, acc = frame_accuracy(
        model, ds,
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        block_size=block_size,
        device=device,
    )
    print(f"\n[eval] {args.split} loss     = {loss:.4f}")
    print(f"[eval] {args.split} accuracy  = {acc * 100:.2f}%")
    print(f"[eval] interpretation: {acc * 100:.1f}% of chord positions had "
          f"argmax = ground truth")


# ---------------------------------------------------------------
#  Main
# ---------------------------------------------------------------

def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = ChordGPT(config).to(device)
    model.load_state_dict(ckpt["model"])

    print(f"[eval] checkpoint = {args.checkpoint} (step {ckpt['step']}, "
          f"reported val_loss = {ckpt['val_loss']:.4f})")
    print(f"[eval] model = n_layer={config.n_layer} n_head={config.n_head} "
          f"n_embd={config.n_embd} block_size={config.block_size}")
    print(f"[eval] device = {device}, mode = {args.mode}")
    print(f"[eval] split = {args.split}")

    if args.mode == "lm":
        run_lm_eval(args, model, ckpt, device)
    else:
        run_harmonize_eval(args, model, ckpt, device)


if __name__ == "__main__":
    main()
