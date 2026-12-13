"""Unified training script for EquiHarm-AR, BiEnc-AR, and EquiHarm-Masked.

Features:
  - Fast bfloat16 mixed precision on NVIDIA GPUs
  - Exponential Moving Average (EMA) weights evaluated alongside raw weights
  - True FREE-GENERATION validation on Hooktheory VALID split for checkpoint selection
  - Full-song 16th-note melody + 8th/16th-note chord grid
  - Optional harmony-only joint training + melody dropout + scheduled exposure noise
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler

from .data import (
    HarmonizationDataset,
    collate_harmonization_batch,
    load_or_build_split,
)
from .decoding import evaluate_model_on_songs
from .metrics import evaluate_predictions, format_metrics_summary
from .models.bienc_ar import BiEncAR, BiEncARConfig
from .models.equiharm_ar import EquiHarmAR, EquiHarmARConfig
from .models.equiharm_masked import EquiHarmMasked, EquiHarmMaskedConfig
from .models.equiharm_v2 import EquiHarmARV2, EquiHarmMaskedV2, EquiHarmV2Config


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups songs of similar length into batches with shuffled buckets for 2x throughput."""

    def __init__(self, lengths: list[int], batch_size: int, drop_last: bool = True, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        # Add small jitter to lengths so bucket boundaries vary every epoch
        indices = list(range(len(self.lengths)))
        indices.sort(key=lambda i: self.lengths[i] + rng.uniform(-16, 16))
        batches = [
            indices[i : i + self.batch_size]
            for i in range(0, len(indices), self.batch_size)
        ]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        # Warmup decay so early steps don't drag EMA behind
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_model(args: argparse.Namespace) -> tuple[nn.Module, dict[str, Any]]:
    if args.arch == "equiharm_ar":
        cfg = EquiHarmARConfig(
            d_fiber=args.d_fiber,
            n_enc_layers=args.n_enc_layers,
            n_dec_layers=args.n_dec_layers,
            n_local_heads=args.n_local_heads,
            n_global_heads=args.n_global_heads,
            n_pitch_heads=args.n_pitch_heads,
            dropout=args.dropout,
            chord_stride=args.chord_stride,
            max_seq_len=max(1024, args.max_mel_len),
        )
        return EquiHarmAR(cfg), cfg.to_dict()
    elif args.arch == "bienc_ar":
        cfg = BiEncARConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_enc_layers=args.n_enc_layers,
            n_dec_layers=args.n_dec_layers,
            dropout=args.dropout,
            chord_stride=args.chord_stride,
            max_seq_len=max(1024, args.max_mel_len),
        )
        return BiEncAR(cfg), cfg.to_dict()
    elif args.arch == "equiharm_masked":
        cfg = EquiHarmMaskedConfig(
            d_fiber=args.d_fiber,
            n_enc_layers=args.n_enc_layers,
            n_dec_layers=args.n_dec_layers,
            n_local_heads=args.n_local_heads,
            n_global_heads=args.n_global_heads,
            n_pitch_heads=args.n_pitch_heads,
            dropout=args.dropout,
            chord_stride=args.chord_stride,
            max_seq_len=max(1024, args.max_mel_len),
            full_mask_prob=args.full_mask_prob,
        )
        return EquiHarmMasked(cfg), cfg.to_dict()
    elif args.arch == "equiharm_masked_v2":
        cfg = EquiHarmV2Config(
            d_fiber=args.d_fiber,
            n_enc_layers=args.n_enc_layers,
            n_dec_layers=args.n_dec_layers,
            n_local_heads=args.n_local_heads,
            n_global_heads=args.n_global_heads,
            n_pitch_heads=args.n_pitch_heads,
            dropout=args.dropout,
            drop_path=args.drop_path,
            chord_stride=args.chord_stride,
            max_seq_len=max(1024, args.max_mel_len),
            full_mask_prob=args.full_mask_prob,
            chroma_soft_eps=args.chroma_soft_eps,
        )
        return EquiHarmMaskedV2(cfg), cfg.to_dict()
    elif args.arch == "equiharm_ar_v2":
        cfg = EquiHarmV2Config(
            d_fiber=args.d_fiber,
            n_enc_layers=args.n_enc_layers,
            n_dec_layers=args.n_dec_layers,
            n_local_heads=args.n_local_heads,
            n_global_heads=args.n_global_heads,
            n_pitch_heads=args.n_pitch_heads,
            dropout=args.dropout,
            drop_path=args.drop_path,
            chord_stride=args.chord_stride,
            max_seq_len=max(1024, args.max_mel_len),
            chroma_soft_eps=args.chroma_soft_eps,
        )
        return EquiHarmARV2(cfg), cfg.to_dict()
    else:
        raise ValueError(f"Unknown arch: {args.arch}")


def make_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "emb" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


@torch.no_grad()
def eval_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n_batches = 0
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_amp and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with amp_ctx:
            out = model(batch)
            _, stats = model.compute_loss(batch, out)
        for k, v in stats.items():
            sums[k] = sums.get(k, 0.0) + v
        n_batches += 1
    return {k: v / max(1, n_batches) for k, v in sums.items()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train next-gen melody harmonization models.")
    p.add_argument("--arch", required=True, choices=["equiharm_ar", "bienc_ar", "equiharm_masked", "equiharm_masked_v2", "equiharm_ar_v2"])
    p.add_argument("--run-name", required=True)
    p.add_argument("--data-path", default="data_sync/Hooktheory.json.gz")
    p.add_argument("--cache-dir", default="cache/v2")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--include-harmony-only", action="store_true")
    p.add_argument("--melody-dropout", type=float, default=0.0)
    p.add_argument("--prev-corrupt-prob", type=float, default=0.0)
    p.add_argument("--chord-stride", type=int, default=2, choices=[1, 2])
    p.add_argument("--max-mel-len", type=int, default=512)
    p.add_argument("--no-transpose-aug", action="store_true")
    p.add_argument("--augment-musical", action="store_true")

    # Model size
    p.add_argument("--d-fiber", type=int, default=48)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-enc-layers", type=int, default=6)
    p.add_argument("--n-dec-layers", type=int, default=6)
    p.add_argument("--n-local-heads", type=int, default=2)
    p.add_argument("--n-global-heads", type=int, default=2)
    p.add_argument("--n-pitch-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--drop-path", type=float, default=0.08)
    p.add_argument("--chroma-soft-eps", type=float, default=0.08)
    p.add_argument("--full-mask-prob", type=float, default=0.25)

    # Optimization
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--eval-every", type=int, default=3)
    p.add_argument("--eval-val-songs", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--init-from", default="", help="Optional checkpoint path to initialize model weights from.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{args.run_name}] Loading Hooktheory splits (stride={args.chord_stride}, include_harm_only={args.include_harmony_only})...")
    train_songs = load_or_build_split(
        "train", data_path=args.data_path, cache_dir=args.cache_dir,
        include_harmony_only=args.include_harmony_only,
    )
    val_songs = load_or_build_split(
        "valid", data_path=args.data_path, cache_dir=args.cache_dir,
        include_harmony_only=False,
    )
    print(f"[{args.run_name}] Loaded {len(train_songs)} train songs, {len(val_songs)} val songs.")

    train_ds = HarmonizationDataset(
        train_songs,
        max_mel_len=args.max_mel_len,
        chord_stride=args.chord_stride,
        augment_transpose=not args.no_transpose_aug,
        augment_musical=args.augment_musical,
        melody_dropout_prob=args.melody_dropout,
        random_crop=True,
    )
    val_ds = HarmonizationDataset(
        val_songs,
        max_mel_len=768,
        chord_stride=args.chord_stride,
        augment_transpose=False,
        melody_dropout_prob=0.0,
        random_crop=False,
    )

    train_lengths = [min(s["T"], args.max_mel_len) for s in train_songs]
    batch_sampler = LengthBucketBatchSampler(train_lengths, batch_size=args.batch_size, drop_last=True, seed=args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_harmonization_batch,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_harmonization_batch,
        pin_memory=True,
    )

    model, cfg_dict = build_model(args)
    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd = init_ckpt.get("raw_state_dict") or init_ckpt["model_state_dict"]
        model.load_state_dict(sd)
        print(f"[{args.run_name}] Initialized weights from {args.init_from} (ep {init_ckpt.get('epoch')})")
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.run_name}] Model {args.arch}: {n_params:,} parameters ({n_params/1e6:.2f}M)")
    ema = ModelEMA(model, decay=args.ema_decay)

    optimizer = make_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(total_steps * args.warmup_ratio))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Deterministic validation subset for fast free-gen tracking during training
    val_subset = val_songs[: args.eval_val_songs] if args.eval_val_songs < len(val_songs) else val_songs
    model_type = "masked" if args.arch in ("equiharm_masked", "equiharm_masked_v2") else "ar"

    history: list[dict[str, Any]] = []
    best_score = -1.0
    global_step = 0
    t0 = time.time()

    meta = {
        "run_name": args.run_name,
        "arch": args.arch,
        "config": cfg_dict,
        "n_params": n_params,
        "args": vars(args),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_batches = 0
        ep_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)

        # Ramp previous-chord corruption gently from 0 to target over first 20% of training
        cur_corrupt = args.prev_corrupt_prob * min(1.0, epoch / max(1, args.epochs * 0.2))

        for b_idx, batch in enumerate(train_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if args.arch in ("equiharm_masked", "equiharm_masked_v2"):
                    out = model(batch)
                else:
                    out = model(batch, prev_chord_corrupt_prob=cur_corrupt)
                loss, stats = model.compute_loss(batch, out, label_smoothing=args.label_smoothing)
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            ep_loss += stats["total"]
            ep_batches += 1

            if (b_idx + 1) % args.grad_accum == 0 or (b_idx + 1) == len(train_loader):
                lr_now = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                ema.update(model, global_step)

        train_loss = ep_loss / max(1, ep_batches)
        ep_sec = time.time() - ep_t0

        # Evaluate validation loss on EMA model
        val_stats = eval_val_loss(ema.ema, val_loader, device)
        row: dict[str, Any] = {
            "epoch": epoch,
            "step": global_step,
            "lr": get_lr(global_step),
            "train_loss": train_loss,
            "val_loss": val_stats,
            "ep_sec": round(ep_sec, 1),
        }

        do_freegen = (epoch % args.eval_every == 0) or (epoch == args.epochs) or (epoch == 1)
        if do_freegen:
            fg_t0 = time.time()
            preds, extra = evaluate_model_on_songs(
                ema.ema,
                val_subset,
                model_type=model_type,
                chord_stride=args.chord_stride,
                max_mel_len=768,
                batch_size=32,
                device=device,
            )
            fg_metrics = evaluate_predictions(val_subset, preds, stride=args.chord_stride)
            fg_metrics.update(extra)
            fg_sec = time.time() - fg_t0
            row["val_freegen"] = fg_metrics

            # Composite selection score: harmonic fidelity (chroma_f1 + majmin_acc + root_acc) + harmonic rhythm F1
            score = (
                0.40 * fg_metrics["chroma_f1"]
                + 0.30 * fg_metrics["majmin_acc"]
                + 0.20 * fg_metrics["exact_acc"]
                + 0.10 * fg_metrics["hr_f1_tol2"]
            )
            row["selection_score"] = score
            print(
                f"[{args.run_name}] Ep {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | "
                f"tr={train_loss:.3f} val={val_stats['total']:.3f} (act={val_stats['action']:.3f} new={val_stats['new_chord']:.3f} key={val_stats['key']:.3f}) | "
                f"FG({fg_sec:.1f}s): Root={fg_metrics['root_acc']:.4f} MajMin={fg_metrics['majmin_acc']:.4f} "
                f"Ex26={fg_metrics['exact_acc']:.4f} ChrF1={fg_metrics['chroma_f1']:.4f} Bass={fg_metrics['bass_acc']:.4f} "
                f"HR_F1={fg_metrics['hr_f1_tol2']:.4f} KeyT={fg_metrics.get('key_tonic_acc', 0):.4f} "
                f"Score={score:.4f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                ckpt = {
                    "arch": args.arch,
                    "config": cfg_dict,
                    "epoch": epoch,
                    "step": global_step,
                    "best_score": best_score,
                    "val_freegen": fg_metrics,
                    "model_state_dict": ema.ema.state_dict(),
                    "raw_state_dict": model.state_dict(),
                }
                torch.save(ckpt, run_dir / "best.pt")
                print(f"[{args.run_name}]   -> Saved new best.pt (score={best_score:.4f})", flush=True)
        else:
            print(
                f"[{args.run_name}] Ep {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | "
                f"tr={train_loss:.3f} val={val_stats['total']:.3f} (act={val_stats['action']:.3f} new={val_stats['new_chord']:.3f})",
                flush=True,
            )

        history.append(row)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))

    # Final full VALID evaluation on best checkpoint
    best_ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    ema.ema.load_state_dict(best_ckpt["model_state_dict"])
    full_preds, full_extra = evaluate_model_on_songs(
        ema.ema, val_songs, model_type=model_type,
        chord_stride=args.chord_stride, max_mel_len=768, batch_size=32, device=device,
    )
    full_m = evaluate_predictions(val_songs, full_preds, stride=args.chord_stride)
    full_m.update(full_extra)
    (run_dir / "val_full_metrics.json").write_text(json.dumps(full_m, indent=2))
    print(f"\n[{args.run_name}] Total train time: {(time.time() - t0)/60:.1f} min")
    print(format_metrics_summary(full_m, f"{args.run_name} FULL VALID (EMA best ep {best_ckpt['epoch']})"), flush=True)


if __name__ == "__main__":
    main()
