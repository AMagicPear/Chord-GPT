"""Training loop for ChordGPT.

Three modes:
  --data-kind chord    Phase 0 baseline: chord-progression completion only
  --data-kind melody   Phase 1: melody-conditioned chord generation
  --data-kind unified  Phase 1+ : same vocab as 'melody', but training data
                              also includes the harmony-only songs (with
                              all-MEL_REST in melody positions). One model
                              covers both conditioned and unconditional
                              generation. (recommended default)

All modes use the same underlying decoder-only Transformer. The data
kind changes the dataset and the vocab size / block size defaults.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .chord_vocab import PAD_TOKEN, VOCAB_SIZE
from .dataset import build_dataset, build_melody_dataset
from .melody_parser import VOCAB_SIZE as MEL_VOCAB_SIZE
from .model import ChordGPT, GPTConfig

_DEFAULT_BLOCK_SIZES = {
    "chord": 64,
    "melody": 256,
    "unified": 256,
}
_DEFAULT_VOCAB_SIZES = {
    "chord": VOCAB_SIZE + 1,
    "melody": MEL_VOCAB_SIZE,
    "unified": MEL_VOCAB_SIZE,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train ChordGPT on Hooktheory (chord-only or melody-conditioned)."
    )
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=0,
                   help="0 = use default for --data-kind "
                        f"(chord={_DEFAULT_BLOCK_SIZES['chord']}, "
                        f"melody={_DEFAULT_BLOCK_SIZES['melody']})")
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.add_argument("--data-path", default="data/Hooktheory.json.gz")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=0,
                   help="Stop training after this many eval rounds without "
                        "improvement (0 = disabled)")
    p.add_argument("--data-kind", choices=["chord", "melody", "unified"], default="unified",
                   help="'chord' = Phase 0 baseline (chord-only); "
                        "'melody' = Phase 1 (melody-conditioned only); "
                        "'unified' = melody + chord-only both as one vocab (default).")
    return p.parse_args()


def pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def lr_schedule(step: int, warmup: int, total: int, peak_lr: float) -> float:
    """Linear warmup, then cosine decay to 10% of peak."""
    if step < warmup:
        return peak_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    cos = 0.5 * (1 + math.cos(math.pi * progress))
    return peak_lr * (0.1 + 0.9 * cos)


@torch.no_grad()
def estimate_loss(
    model: ChordGPT,
    train_data,
    val_data,
    *,
    batch_size: int,
    block_size: int,
    device: torch.device,
    eval_batches: int,
    mask_melody: bool,
) -> dict[str, float]:
    out: dict[str, float] = {}
    model.eval()
    for name, dataset in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_batches):
            try:
                x, y = dataset.get_batch(
                    batch_size, block_size, device=device, mask_melody=mask_melody
                )
            except TypeError:
                # ChordDataset doesn't accept mask_melody
                x, y = dataset.get_batch(batch_size, block_size, device=device)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.block_size <= 0:
        args.block_size = _DEFAULT_BLOCK_SIZES[args.data_kind]
    vocab_size = _DEFAULT_VOCAB_SIZES[args.data_kind]

    device = pick_device(args.device)
    print(f"[train] device={device}  data-kind={args.data_kind}")

    print("[train] loading datasets …")
    if args.data_kind == "chord":
        train_ds = build_dataset(
            "train", data_path=args.data_path, cache_dir=args.cache_dir
        )
        val_ds = build_dataset(
            "val", data_path=args.data_path, cache_dir=args.cache_dir
        )
    else:
        include_chord_only = (args.data_kind == "unified")
        train_ds = build_melody_dataset(
            "train",
            data_path=args.data_path, cache_dir=args.cache_dir,
            include_chord_only=include_chord_only,
            cache_name_suffix=("_unified" if include_chord_only else ""),
        )
        val_ds = build_melody_dataset(
            "val",
            data_path=args.data_path, cache_dir=args.cache_dir,
            include_chord_only=include_chord_only,
            cache_name_suffix=("_unified" if include_chord_only else ""),
        )
    print(f"[train] songs: train={len(train_ds)} val={len(val_ds)}")

    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = ChordGPT(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] vocab={vocab_size}, block={args.block_size}, "
          f"params={n_params:,}")

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"train_log_{args.data_kind}.jsonl"

    best_val = float("inf")
    bad_evals = 0
    t0 = time.time()
    mask_melody = (args.data_kind != "chord")
    with log_path.open("w") as log_fh:
        for step in range(args.steps):
            lr = lr_schedule(step, args.warmup, args.steps, args.lr)
            for group in opt.param_groups:
                group["lr"] = lr

            try:
                x, y = train_ds.get_batch(
                    args.batch_size, args.block_size, device=device,
                    mask_melody=mask_melody,
                )
            except TypeError:
                x, y = train_ds.get_batch(
                    args.batch_size, args.block_size, device=device
                )
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            if step % args.log_every == 0:
                print(f"step {step:>5d}  lr={lr:.2e}  loss={loss.item():.4f}")

            if step > 0 and (step % args.eval_every == 0 or step == args.steps - 1):
                losses = estimate_loss(
                    model,
                    train_ds,
                    val_ds,
                    batch_size=args.batch_size,
                    block_size=args.block_size,
                    device=device,
                    eval_batches=args.eval_batches,
                    mask_melody=mask_melody,
                )
                elapsed = time.time() - t0
                record = {
                    "step": step,
                    "lr": lr,
                    "train_loss": losses["train"],
                    "val_loss": losses["val"],
                    "elapsed_s": round(elapsed, 1),
                }
                log_fh.write(json.dumps(record) + "\n")
                log_fh.flush()
                print(
                    f"step {step:>5d}  train_loss={losses['train']:.4f}  "
                    f"val_loss={losses['val']:.4f}  ({elapsed:.1f}s)"
                )
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    bad_evals = 0
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "config": asdict(config),
                            "args": vars(args),
                            "step": step,
                            "val_loss": best_val,
                        },
                        out_dir / f"best_{args.data_kind}.pt",
                    )
                    print(f"[train] new best val loss {best_val:.4f} — saved checkpoint")
                else:
                    bad_evals += 1
                    if args.patience > 0 and bad_evals >= args.patience:
                        print(
                            f"[train] early stopping: val loss did not improve "
                            f"for {args.patience} eval rounds (best = {best_val:.4f})"
                        )
                        break

    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(config),
            "args": vars(args),
            "step": args.steps,
            "val_loss": best_val,
        },
        out_dir / f"final_{args.data_kind}.pt",
    )
    print(f"[train] done. best val loss = {best_val:.4f}")


if __name__ == "__main__":
    main()