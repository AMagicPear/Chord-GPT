"""Take a user-supplied melody and produce a chord progression.

Usage:
    python scripts/harmonize.py --melody "60,62,64,65,67,69,71,72" \
        --num-bars 8 --temperature 0.8 --top-k 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from src.chord_vocab import decode_chord
from src.melody_parser import (
    BAR_TOKEN,
    BOS_TOKEN,
    CHORD_TOKEN_OFFSET,
    EOS_TOKEN,
    MEL_REST,
    frames_per_bar_for_meter,
    is_chord_token,
    is_melody_token,
    song_to_unrolled_sequence,
)
from src.model import ChordGPT, GPTConfig

try:
    import musicpy
    import musicpy.algorithms
except Exception:  # pragma: no cover
    musicpy = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a chord progression conditioned on a user melody."
    )
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--melody", required=True,
                   help="Comma-separated MIDI pitches (one per beat). "
                        "Use 'rest' or '_' for silence.")
    p.add_argument("--num-bars", type=int, default=8)
    p.add_argument("--beats-per-bar", type=int, default=4)
    p.add_argument("--beat-unit", type=int, default=4,
                   help="Denominator of the time signature (4 for quarter-note beat, "
                        "8 for compound time). Combined with --beats-per-bar this is "
                        "'beats/bar / beat-unit', e.g. '4 4' or '6 8'.")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_melody(spec: str) -> list[int]:
    """Parse comma-separated pitches; 'rest' / '_' becomes -1."""
    out: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if tok.lower() in {"rest", "r", "_", "-", ""}:
            out.append(-1)
        else:
            out.append(int(tok))
    return out


def expand_melody(pitches: list[int], beats_per_bar: int, num_bars: int) -> list[int]:
    """Repeat or truncate `pitches` to fill `num_bars * beats_per_bar` beats."""
    target = num_bars * beats_per_bar
    if not pitches:
        pitches = [-1] * beats_per_bar
    if len(pitches) < target:
        return (pitches * ((target // len(pitches)) + 1))[:target]
    return pitches[:target]


def build_input_sequence(
    pitches_per_beat: list[int], beats_per_bar: int, num_bars: int,
    beat_unit: int = 4,
) -> list[int]:
    """Build the unrolled token sequence with melody filled in.

    A single synthetic chord spans the whole piece so the parser has
    something to anchor against; the model will replace every chord
    position via sampling during inference.
    """
    melody_notes = []
    for i, p in enumerate(pitches_per_beat):
        if p < 0:
            continue
        onset = i
        melody_notes.append({
            "onset": float(onset),
            "offset": float(onset + 1),
            "octave": 0,
            "pitch_class": int(p) % 12,
        })
    # Whole-song placeholder chord so the parser keeps a uniform frame grid.
    harmony = [{
        "onset": 0,
        "offset": beats_per_bar * num_bars,
        "root_pitch_class": 0,
        "root_position_intervals": [4, 3],
        "inversion": 0,
    }]
    total_beats = beats_per_bar * num_bars
    frames_per_bar = frames_per_bar_for_meter(beats_per_bar, beat_unit)
    return song_to_unrolled_sequence(
        melody_notes, harmony, total_beats,
        frames_per_bar=frames_per_bar,
    )


@torch.no_grad()
def generate_melody_conditioned(
    model: ChordGPT,
    input_seq: list[int],
    *,
    device: torch.device,
    temperature: float = 0.8,
    top_k: int = 20,
) -> list[int]:
    """Predict chord tokens, keeping melody and special positions fixed.

    Iterates position-by-position through the full sequence. At each
    chord position we run the model on the prefix, mask non-chord logits,
    apply temperature + top-k, and sample. Other positions pass through
    unchanged.
    """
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
        logits = logits[:, -1, :].clone()                  # (1, vocab)

        # Mask: only the 1140 chord tokens are legal predictions here.
        mask = torch.full_like(logits, float("-inf"))
        chord_end = CHORD_TOKEN_OFFSET + 1140
        mask[:, CHORD_TOKEN_OFFSET:chord_end] = logits[
            :, CHORD_TOKEN_OFFSET:chord_end
        ]
        logits = mask / max(temperature, 1e-5)

        if top_k is not None and top_k < logits.size(-1):
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        sampled = int(torch.multinomial(probs, num_samples=1).item())
        out[pos] = sampled
    return out


def chord_token_label(token: int) -> str:
    """Render a chord token id as a short readable label."""
    if musicpy is None:
        return f"tok{token}"
    chord_id = token - CHORD_TOKEN_OFFSET
    root, ch = decode_chord(chord_id)
    detected = musicpy.algorithms.detect(ch, get_chord_type=True)
    if detected.chord_type is not None:
        name = detected.root + detected.chord_type
        return name.replace(" major", "").replace(" minor", "m")
    return f"<root{root}>"


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    pitches = expand_melody(
        parse_melody(args.melody), args.beats_per_bar, args.num_bars
    )

    input_seq = build_input_sequence(
        pitches, args.beats_per_bar, args.num_bars
    )

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = ChordGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    torch.manual_seed(args.seed)
    output_seq = generate_melody_conditioned(
        model, input_seq, device=device,
        temperature=args.temperature, top_k=args.top_k,
    )

    chord_tokens: list[int] = [t for t in output_seq if is_chord_token(t)]
    bar_count = len(chord_tokens) // 16  # 16 frames / beat * 4 beats / bar
    print()
    print(f"=== Melody ({len(pitches)} beats, {args.num_bars} bars) ===")
    print("  pitches: " + " ".join(
        f"{('r' if p < 0 else str(p)):>3}" for p in pitches
    ))
    print()
    print(f"=== Generated chords ({len(chord_tokens)} frames, {bar_count} bars) ===")
    by_bar: list[list[str]] = [[] for _ in range(bar_count)]
    for i, t in enumerate(chord_tokens):
        by_bar[i // 16].append(chord_token_label(t))
    for bar_idx, bar_labels in enumerate(by_bar, 1):
        unique = sorted(set(bar_labels))
        if len(unique) <= 4:
            print(f"  bar {bar_idx}: {unique}")
        else:
            print(f"  bar {bar_idx}: {bar_labels[0]} ... {bar_labels[-1]} "
                  f"({len(set(bar_labels))} unique chords across {len(bar_labels)} frames)")


if __name__ == "__main__":
    main()