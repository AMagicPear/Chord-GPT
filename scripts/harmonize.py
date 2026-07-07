"""Take a user-supplied melody and produce a chord progression.

Tonnetz version: detects the melody's key via Krumhansl-Schmuckler,
transposes to relative pitch, runs the model, then renders output chords
in the detected key.

Usage:
    python scripts/harmonize.py --melody "60,62,64,65,67,69,71,72" \\
        --num-bars 8 --temperature 0.8 --top-k 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from src.key_detector import detect_key, key_to_str, note_name_to_pitch_class
from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    CHORD_VOCAB_END,
    frames_per_bar_for_meter,
    is_chord_token,
    is_melody_token,
    song_to_unrolled_sequence,
)
from src.chord_vocab import chord_label
from src.model import ChordGPT, GPTConfig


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
    p.add_argument("--key", default=None,
                   help="Manual tonic note name (e.g. 'C', 'C#', 'Db', 'Bb'). "
                        "Combine with --mod to set the mode. If omitted, "
                        "Krumhansl-Schmuckler auto-detection runs on the "
                        "melody. Case-insensitive; both sharp and flat "
                        "spelling accepted.")
    p.add_argument("--mod", default="major", choices=("major", "minor"),
                   help="Mode for --key (default 'major'). Ignored when "
                        "--key is not provided.")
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
    pitches_per_beat: list[int],
    beats_per_bar: int,
    num_bars: int,
    tonic_pitch_class: int,
    beat_unit: int = 4,
) -> list[int]:
    """Build the unrolled token sequence with melody in RELATIVE pitch.

    pitches_per_beat: absolute MIDI pitches (one per beat, where a
        "beat" follows the MIDI time-signature convention: beat_unit=4
        → quarter, beat_unit=8 → eighth).
    tonic_pitch_class: the song's tonic (used to convert to relative).
    """
    melody_notes = []
    # Convert MIDI beats → quarter-note beats so the model's frame grid
    # (16th-note resolution, 4 frames per quarter) is consistent across
    # all beat_units. Without this, 6/8 melodies would expand into
    # twice as many "bars" of chord tokens (one 6/8 bar = 3 quarters
    # = 12 frames, but beats_per_bar * num_bars yields 6 eighths/bar
    # = 24 frames at the wrong rate).
    beats_to_quarters = 4 / beat_unit
    for i, p in enumerate(pitches_per_beat):
        if p < 0:
            continue
        onset = i * beats_to_quarters
        # Store ABSOLUTE pitch class here; align_song_to_frames will
        # convert to relative (offset from tonic) via a single
        # subtraction.  Pre-converting would double-shift the melody.
        absolute_pc = int(p) % 12
        # Octave 0 for all notes — the model uses a small octave range
        # relative to the tonic, and inference rarely spans > 1 octave.
        melody_notes.append({
            "onset": float(onset),
            "offset": float(onset + beats_to_quarters),
            "octave": 0,
            "pitch_class": absolute_pc,
        })
    # Whole-song placeholder chord so the parser keeps a uniform frame grid.
    # Use tonic-relative root_pitch = 0 (i.e. I chord relative).
    total_beats_quarter = beats_per_bar * num_bars * beats_to_quarters
    harmony = [{
        "onset": 0,
        "offset": float(total_beats_quarter),
        "root_pitch_class": tonic_pitch_class,    # I chord in absolute
        "root_position_intervals": [4, 3],         # major triad
        "inversion": 0,
    }]
    frames_per_bar = frames_per_bar_for_meter(beats_per_bar, beat_unit)
    return song_to_unrolled_sequence(
        melody_notes, harmony, total_beats_quarter,
        tonic_pitch_class=tonic_pitch_class,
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
    """Predict chord tokens, keeping melody and special positions fixed."""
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

        # Mask: only the chord tokens are legal here.
        mask = torch.full_like(logits, float("-inf"))
        mask[:, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END] = logits[
            :, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END
        ]
        logits = mask / max(temperature, 1e-5)

        if top_k is not None and top_k < logits.size(-1):
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        sampled = int(torch.multinomial(probs, num_samples=1).item())
        # Defensive: if multinomial sampled an illegal token (e.g. PAD)
        # due to a numerical edge case on some backends, fall back to
        # the mode (highest-probability legal chord token).
        if not is_chord_token(sampled):
            mask_id = torch.argmax(logits[:, CHORD_TOKEN_OFFSET:CHORD_VOCAB_END], dim=-1)
            sampled = int((CHORD_TOKEN_OFFSET + mask_id).item())
        out[pos] = sampled
    return out


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    pitches = expand_melody(
        parse_melody(args.melody), args.beats_per_bar, args.num_bars
    )

    # Detect the key from the user's melody.
    if args.key is not None:
        tonic = note_name_to_pitch_class(args.key)
        mode = args.mod
        print(f"[harmonize] using manual key: {key_to_str(tonic, mode)}")
    else:
        tonic, mode, corr = detect_key(pitches)
        print(f"[harmonize] detected key: {key_to_str(tonic, mode)} "
              f"(correlation {corr:.3f})")

    input_seq = build_input_sequence(
        pitches, args.beats_per_bar, args.num_bars,
        tonic_pitch_class=tonic,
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

    # Convert chord tokens from Tonnetz to (relative_root, quality, midi_pitches).
    # scale_pitch=tonic converts the relative root to absolute pitch class.
    chord_tokens: list[int] = [t for t in output_seq if is_chord_token(t)]
    bar_count = len(chord_tokens) // 16

    print()
    print(f"=== Melody ({len(pitches)} beats, {args.num_bars} bars) ===")
    print("  pitches: " + " ".join(
        f"{('r' if p < 0 else str(p)):>3}" for p in pitches
    ))
    print()
    print(f"=== Generated chords ({len(chord_tokens)} frames, {bar_count} bars) ===")
    by_bar: list[list[str]] = [[] for _ in range(bar_count)]
    for i, t in enumerate(chord_tokens):
        # chord_label renders with scale_pitch so labels are in detected key
        token_id = t - CHORD_TOKEN_OFFSET
        if 0 <= token_id < CHORD_VOCAB_SIZE:
            by_bar[i // 16].append(chord_label(token_id, scale_pitch=tonic))
        else:
            by_bar[i // 16].append(f"<bad:{token_id}>")
    for bar_idx, bar_labels in enumerate(by_bar, 1):
        unique = sorted(set(bar_labels))
        if len(unique) <= 4:
            print(f"  bar {bar_idx}: {unique}")
        else:
            print(f"  bar {bar_idx}: {bar_labels[0]} ... {bar_labels[-1]} "
                  f"({len(set(bar_labels))} unique chords across {len(bar_labels)} frames)")


if __name__ == "__main__":
    main()