"""Phase 1D: Diversity metrics.

For each test song, sample N times from the model and compute:
  - distinct-1, distinct-2: fraction of unique unigrams / bigrams
  - self-BLEU-2, self-BLEU-3: average BLEU score when treating one
    sample as hypothesis and the others as references (lower = more diverse)

Outputs: experiments/results/diversity.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    CHORD_VOCAB_END,
    is_chord_token,
    song_to_unrolled_sequence,
    BAR_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    MEL_REST,
)
from src.dataset import build_melody_dataset
from src.model import GPTConfig, ChordGPT


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt")
    p.add_argument("--split", default="test")
    p.add_argument("--n-songs", type=int, default=100,
                   help="Number of test songs to sample from")
    p.add_argument("--n-samples", type=int, default=10,
                   help="Number of samples per song")
    p.add_argument("--window-len", type=int, default=64)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="experiments/results/diversity.json")
    p.add_argument("--compile", action="store_true",
                   help="Wrap model with torch.compile for speed.")
    return p.parse_args()


def pick_device(arg):
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def generate_for_window(model, input_seq, device, temperature=1.0, top_k=40):
    """Generate chord predictions for a window (melody fixed, chords vary)."""
    block_size = model.config.block_size
    n = len(input_seq)
    out = list(input_seq)
    for pos in range(n):
        if not is_chord_token(out[pos]):
            continue
        start = max(0, pos - block_size)
        idx = torch.tensor([out[start:pos]], dtype=torch.long, device=device)
        if idx.size(1) == 0:
            continue
        logits, _ = model(idx)
        logits = logits[:, -1, :].clone()
        mask = torch.full_like(logits, float("-inf"))
        mask[:, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END] = logits[
            :, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END
        ]
        logits = mask / max(temperature, 1e-5)
        if top_k is not None and top_k < logits.size(-1):
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        out[pos] = int(torch.multinomial(probs, num_samples=1).item())
    return out


@torch.no_grad()
def generate_n_samples_batched(
    model, input_seq: list[int], n_samples: int, device,
    temperature: float = 1.0, top_k: int = 40, compile_model: bool = False,
):
    """Generate N independent chord samples from one melody in a single
    batched autoregressive pass.

    Builds an (n_samples, T) tensor by replicating the melody, then runs
    one forward per chord position on all N samples at once. Each sample
    carries its own random state via torch.randint seeds.
    """
    block_size = model.config.block_size
    n = len(input_seq)
    if compile_model:
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except Exception as e:
            print(f"[diversity] torch.compile skipped: {e}")

    # Replicate melody across batch dim
    base = list(input_seq)
    while len(base) < block_size:
        base.append(0)
    base = base[-block_size:]

    # outputs[b, pos] = the chord token for sample b at position pos
    outputs = [list(base) for _ in range(n_samples)]
    # Seed each sample with independent RNG so multinomial differs
    rngs = [torch.Generator(device=device).manual_seed(int(torch.empty((), device=device).uniform_().item() * 1e9)) for _ in range(n_samples)]

    for pos in range(n):
        if pos >= block_size or not is_chord_token(base[pos]):
            continue
        start = max(0, pos - block_size)
        # Build batch input: each sample uses its own output[start:pos]
        x = torch.tensor(
            [[out[start:pos] for out in outputs]], dtype=torch.long
        ).squeeze(0)  # actually need (n_samples, pos-start)
        x = torch.tensor(
            [out[start:pos] for out in outputs], dtype=torch.long, device=device,
        )
        if x.size(1) == 0:
            continue
        logits, _ = model(x)
        logits = logits[:, -1, :].clone()
        # Mask to chord vocab only
        mask = torch.full_like(logits, float("-inf"))
        mask[:, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END] = logits[
            :, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END
        ]
        logits = mask / max(temperature, 1e-5)
        if top_k is not None and top_k < logits.size(-1):
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        # Sample independently per sample
        for b in range(n_samples):
            idx = int(torch.multinomial(probs[b], num_samples=1, generator=rngs[b]).item())
            outputs[b][pos] = idx
    return outputs


def extract_chord_subseq(seq: list[int]) -> list[int]:
    """Extract just the chord tokens from a sequence, as raw Tonnetz values."""
    return [t - CHORD_TOKEN_OFFSET for t in seq if is_chord_token(t)]


def distinct_n(samples: list[list[int]], n: int) -> float:
    """Fraction of distinct n-grams across all samples."""
    all_ngrams = []
    for s in samples:
        if len(s) < n:
            continue
        for i in range(len(s) - n + 1):
            all_ngrams.append(tuple(s[i:i + n]))
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def self_bleu(samples: list[list[int]], n: int) -> float:
    """Average self-BLEU-n across samples.

    For each sample, compute BLEU-n using the other samples as references,
    then average across all samples.
    """
    if len(samples) < 2:
        return 0.0

    def ngrams(seq, k):
        return [tuple(seq[i:i + k]) for i in range(len(seq) - k + 1)]

    def count_overlap(hyp_ngrams, ref_ngrams):
        ref_counts = Counter(ref_ngrams)
        overlap = 0
        for ng in hyp_ngrams:
            if ref_counts[ng] > 0:
                overlap += 1
                ref_counts[ng] -= 1
        return overlap

    total_bleu = 0.0
    for i, hyp in enumerate(samples):
        refs = samples[:i] + samples[i + 1:]
        hyp_ngrams = ngrams(hyp, n)
        if not hyp_ngrams:
            continue
        clipped = count_overlap(hyp_ngrams, [])
        for ref in refs:
            ref_ngrams = ngrams(ref, n)
            clipped += min(count_overlap(hyp_ngrams, ref_ngrams), len(hyp_ngrams))
        precision = clipped / max(len(hyp_ngrams) * len(refs), 1)
        if precision > 0:
            total_bleu += math.exp(min(0, math.log(precision)))
    return total_bleu / len(samples)


def main():
    args = parse_args()
    device = pick_device(args.device)

    test_ds = build_melody_dataset(
        args.split, include_chord_only=True, cache_name_suffix="_unified",
    )
    print(f"[diversity] test songs: {len(test_ds)}")

    rng = random.Random(args.seed)
    song_indices = rng.sample(range(len(test_ds._sequences)),
                              min(args.n_songs, len(test_ds)))

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = ChordGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_dist1 = []
    all_dist2 = []
    all_dist3 = []
    all_bleu2 = []
    all_bleu3 = []
    n_skipped = 0

    for si in song_indices:
        seq = test_ds._sequences[si]
        if len(seq) < args.window_len + 16:
            n_skipped += 1
            continue
        # Take a window
        start = rng.randint(0, len(seq) - args.window_len - 16)
        window = seq[start:start + args.window_len]

        # Sample N times via batched autoregressive (one forward per chord
        # position for all N samples at once).
        outputs = generate_n_samples_batched(
            model, window, args.n_samples, device,
            temperature=args.temperature, top_k=args.top_k,
            compile_model=args.compile,
        )
        samples = [extract_chord_subseq(o) for o in outputs]

        all_dist1.append(distinct_n(samples, 1))
        all_dist2.append(distinct_n(samples, 2))
        all_dist3.append(distinct_n(samples, 3))
        all_bleu2.append(self_bleu(samples, 2))
        all_bleu3.append(self_bleu(samples, 3))

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    results = {
        "checkpoint": args.checkpoint,
        "n_songs_attempted": len(song_indices),
        "n_songs_evaluated": len(all_dist1),
        "n_songs_skipped": n_skipped,
        "n_samples_per_song": args.n_samples,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "distinct_1": mean(all_dist1),
        "distinct_2": mean(all_dist2),
        "distinct_3": mean(all_dist3),
        "self_bleu_2": mean(all_bleu2),
        "self_bleu_3": mean(all_bleu3),
    }

    print(f"\n[diversity] === Results ({results['n_songs_evaluated']} songs, "
          f"{args.n_samples} samples/song, temp={args.temperature}) ===")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[diversity] saved to {out}")


if __name__ == "__main__":
    main()