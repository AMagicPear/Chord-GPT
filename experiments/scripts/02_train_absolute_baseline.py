"""Phase 1B: Train absolute-pitch baseline for ablation.

This trains an IDENTICAL architecture (4-layer, 4-head, 128-dim, same
data, same hyperparameters, same number of steps) but with ABSOLUTE
pitch encoding (the original Phase 2 style):
  - melody pitch_class stays as absolute MIDI pitch class
  - chord token = root_pitch_class * 95 + interval_code (1140 chord tokens)

This gives us the apples-to-apples comparison vs the Tonnetz model:
the only thing that differs is whether the chord encoding is
Tonnetz-relative or chromatic-absolute.

Outputs: checkpoints/best_absolute_unified.pt
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from src.chord_vocab import (
    chord_to_quality,
    bucket_quality,
)
from src.model import ChordGPT, GPTConfig

# Original (Phase 2) vocab constants — we no longer export these from
# chord_vocab since the Tonnetz rewrite removed them. Hardcoded here for
# the absolute-pitch baseline.
INTERVAL_VOCAB_SIZE = 95    # = 22 dyads + ~73 chord types from musicpy


# ---------------------------------------------------------------------------
# Vocab layout (absolute-pitch)
# ---------------------------------------------------------------------------
BOS_TOKEN = 0
EOS_TOKEN = 1
BAR_TOKEN = 2
MEL_REST = 3
MELODY_TOKEN_OFFSET = 4
MELODY_OCTAVE_MIN = -2
MELODY_OCTAVE_MAX = 2
MELODY_VOCAB_END = MELODY_TOKEN_OFFSET + (MELODY_OCTAVE_MAX - MELODY_OCTAVE_MIN + 1) * 12   # = 64
CHORD_TOKEN_OFFSET = MELODY_VOCAB_END
CHORD_VOCAB_SIZE = 12 * INTERVAL_VOCAB_SIZE   # 1140
CHORD_VOCAB_END = CHORD_TOKEN_OFFSET + CHORD_VOCAB_SIZE
PAD_TOKEN = CHORD_VOCAB_END
VOCAB_SIZE = PAD_TOKEN + 1


def melody_token_absolute(octave: int, pitch_class: int) -> int:
    """Encode (octave_offset, ABSOLUTE pitch_class)."""
    if not (MELODY_OCTAVE_MIN <= octave <= MELODY_OCTAVE_MAX):
        return MEL_REST
    if not (0 <= pitch_class < 12):
        return MEL_REST
    return MELODY_TOKEN_OFFSET + (octave - MELODY_OCTAVE_MIN) * 12 + pitch_class


def _intervals_to_cumulative(intervals: list[int]) -> tuple[int, ...]:
    """Convert gaps to cumulative offsets."""
    offsets = []
    running = 0
    for gap in intervals:
        running += gap
        offsets.append(running)
    return tuple(offsets)


def encode_chord_absolute(raw_chord: dict) -> int | None:
    """Encode a Hooktheory chord to (root_pitch_class * 95 + interval_code).

    interval_code is a hash of the cumulative-offset signature, mapped into
    [0, INTERVAL_VOCAB_SIZE). For the ablation study, the exact mapping
    doesn't matter as long as it's consistent and reflects chord shape.

    No tonic conversion — root_pitch_class is used as-is.
    """
    raw_interval = raw_chord.get("root_position_intervals", [])
    sig = _intervals_to_cumulative(raw_interval)
    # Map signature to a code in [0, 95)
    if not sig:
        return raw_chord["root_pitch_class"] % 12 * INTERVAL_VOCAB_SIZE + 0
    # Simple hash: sum of (sig + index-weighted) mod 95
    h = 0
    for i, x in enumerate(sig):
        h = (h * 31 + x * (i + 1)) % 95
    # Reserve code 0 for unison; shift by 1
    interval_code = (h % 94) + 1
    root_pitch = raw_chord["root_pitch_class"] % 12
    return root_pitch * INTERVAL_VOCAB_SIZE + interval_code


# ---------------------------------------------------------------------------
# Frame-level sequence builder (absolute pitch)
# ---------------------------------------------------------------------------
FRAMES_PER_BEAT = 4
FRAMES_PER_BAR = 16


def align_song_to_frames_absolute(melody, chords, total_beats):
    total_frames = max(1, int(total_beats * FRAMES_PER_BEAT))
    melody_at_frame = [MEL_REST] * total_frames
    for note in melody:
        token = melody_token_absolute(
            note.get("octave", 0),
            note.get("pitch_class", 0),
        )
        onset = int(note["onset"] * FRAMES_PER_BEAT)
        offset = max(onset + 1, int(note["offset"] * FRAMES_PER_BEAT))
        for f in range(max(0, onset), min(total_frames, offset)):
            melody_at_frame[f] = token
    chord_at_frame = [None] * total_frames
    for chord in chords:
        token = encode_chord_absolute(chord)
        if token is None:
            continue
        onset = int(chord["onset"] * FRAMES_PER_BEAT)
        offset = max(onset + 1, int(chord["offset"] * FRAMES_PER_BEAT))
        for f in range(max(0, onset), min(total_frames, offset)):
            chord_at_frame[f] = token
    return list(zip(melody_at_frame, chord_at_frame))


def song_to_unrolled_sequence_absolute(melody, chords, total_beats):
    aligned = align_song_to_frames_absolute(melody, chords, total_beats)
    sequence = [BOS_TOKEN]
    frame_idx = 0
    total_frames = len(aligned)
    while frame_idx < total_frames:
        end = min(frame_idx + FRAMES_PER_BAR, total_frames)
        for mel, chord in aligned[frame_idx:end]:
            sequence.append(mel)
            if chord is None:
                sequence.append(MEL_REST)
            else:
                sequence.append(chord + CHORD_TOKEN_OFFSET)
        frame_idx = end
        if frame_idx < total_frames:
            sequence.append(BAR_TOKEN)
    sequence.append(EOS_TOKEN)
    return sequence


# ---------------------------------------------------------------------------
# Hooktheory loader (with tonic — we don't use tonic for encoding here)
# ---------------------------------------------------------------------------
SPLIT_ALIASES = {"train": "TRAIN", "val": "VALID", "test": "TEST"}


def load_full_annotations(split, data_path, cache_dir, cache_name_suffix=""):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"annotations_{split}_abs{cache_name_suffix}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as fh:
            return pickle.load(fh)
    out = {}
    with gzip.open(data_path, "rt") as fh:
        data = json.load(fh)
    wanted = SPLIT_ALIASES[split.lower()]
    for song_id, payload in data.items():
        if payload.get("split") != wanted:
            continue
        annot = payload.get("annotations", {})
        melody = annot.get("melody") or []
        harmony = annot.get("harmony") or []
        if not harmony:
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
        }
    with cache_path.open("wb") as fh:
        pickle.dump(out, fh)
    return out


def build_sequences(split, data_path, cache_dir, include_chord_only=True):
    suffix = "_unified" if include_chord_only else ""
    annots = load_full_annotations(split, data_path, cache_dir, cache_name_suffix=suffix)
    out = {}
    for song_id, annot in annots.items():
        melody = annot["melody"]
        harmony = annot["harmony"]
        if not harmony:
            continue
        if not melody and not include_chord_only:
            continue
        seq = song_to_unrolled_sequence_absolute(melody, harmony, annot["num_beats"])
        if len(seq) > 16:
            out[song_id] = seq
    return out


# ---------------------------------------------------------------------------
# Dataset wrapper
# ---------------------------------------------------------------------------
class AbsoluteMelodyChordDataset:
    def __init__(self, sequences):
        self._sequences = [s for s in sequences.values() if len(s) > 16]
        if not self._sequences:
            raise ValueError("no usable sequences")

    def __len__(self):
        return len(self._sequences)

    def get_batch(self, batch_size, block_size, device, mask_melody=True):
        from src.melody_parser import is_melody_token
        x = torch.zeros((batch_size, block_size), dtype=torch.long)
        y = torch.full((batch_size, block_size), -1, dtype=torch.long)
        for i in range(batch_size):
            seq = random.choice(self._sequences)
            if len(seq) <= block_size + 1:
                xi = seq[:block_size]
                yi_raw = seq[1:block_size + 1] if len(seq) > 1 else [PAD_TOKEN]
            else:
                start = random.randint(0, len(seq) - block_size - 1)
                xi = seq[start:start + block_size]
                yi_raw = seq[start + 1:start + block_size + 1]
            xi = xi + [PAD_TOKEN] * (block_size - len(xi))
            yi_raw = yi_raw + [PAD_TOKEN] * (block_size - len(yi_raw))
            if mask_melody:
                yi = [t if not is_melody_token(t) else -1 for t in yi_raw]
            else:
                yi = yi_raw
            x[i] = torch.tensor(xi, dtype=torch.long)
            y[i] = torch.tensor(yi, dtype=torch.long)
        return x.to(device), y.to(device)


def build_dataset(split, data_path, cache_dir, include_chord_only=True):
    cache_dir = Path(cache_dir)
    cache_path = cache_dir / f"abs_melody_sequences{split}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as fh:
            sequences = pickle.load(fh)
    else:
        sequences = build_sequences(split, data_path, cache_dir, include_chord_only)
        cache_dir.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as fh:
            pickle.dump(sequences, fh)
    return AbsoluteMelodyChordDataset(sequences)


# ---------------------------------------------------------------------------
# Training loop (minimal copy)
# ---------------------------------------------------------------------------
def pick_device(arg):
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def lr_schedule(step, warmup, total, peak_lr):
    if step < warmup:
        return peak_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    cos = 0.5 * (1 + math.cos(math.pi * progress))
    return peak_lr * (0.1 + 0.9 * cos)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, device, n_batches):
    out = {}
    model.eval()
    for name, ds in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(n_batches):
            x, y = ds.get_batch(batch_size, block_size, device=device, mask_melody=True)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=256)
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
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--device", default="mps")
    p.add_argument("--data-path", default="data/Hooktheory.json.gz")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    print(f"[train-absolute] device={device}")

    print("[train-absolute] loading datasets …")
    train_ds = build_dataset("train", args.data_path, args.cache_dir, include_chord_only=True)
    val_ds = build_dataset("val", args.data_path, args.cache_dir, include_chord_only=True)
    print(f"[train-absolute] songs: train={len(train_ds)} val={len(val_ds)}")

    config = GPTConfig(
        vocab_size=VOCAB_SIZE,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = ChordGPT(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train-absolute] vocab={VOCAB_SIZE}, block={args.block_size}, params={n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log_absolute_unified.jsonl"

    best_val = float("inf")
    bad = 0
    t0 = time.time()
    with log_path.open("w") as log_fh:
        for step in range(args.steps):
            lr = lr_schedule(step, args.warmup, args.steps, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = train_ds.get_batch(args.batch_size, args.block_size, device=device, mask_melody=True)
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            if step % args.log_every == 0:
                print(f"step {step:>5d}  lr={lr:.2e}  loss={loss.item():.4f}")

            if step > 0 and (step % args.eval_every == 0 or step == args.steps - 1):
                losses = estimate_loss(model, train_ds, val_ds, args.batch_size,
                                       args.block_size, device, args.eval_batches)
                elapsed = time.time() - t0
                rec = {"step": step, "lr": lr, "train_loss": losses["train"],
                       "val_loss": losses["val"], "elapsed_s": round(elapsed, 1)}
                log_fh.write(json.dumps(rec) + "\n"); log_fh.flush()
                print(f"step {step:>5d}  train_loss={losses['train']:.4f}  val_loss={losses['val']:.4f}  ({elapsed:.1f}s)")
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    bad = 0
                    torch.save({"model": model.state_dict(), "config": asdict(config),
                                "args": vars(args), "step": step, "val_loss": best_val},
                               out_dir / "best_absolute_unified.pt")
                    print(f"[train-absolute] new best {best_val:.4f} — saved")
                else:
                    bad += 1
                    if args.patience > 0 and bad >= args.patience:
                        print(f"[train-absolute] early stop (best {best_val:.4f})")
                        break

    torch.save({"model": model.state_dict(), "config": asdict(config),
                "args": vars(args), "step": args.steps, "val_loss": best_val},
               out_dir / "final_absolute_unified.pt")
    print(f"[train-absolute] done. best val loss = {best_val:.4f}")


if __name__ == "__main__":
    main()
