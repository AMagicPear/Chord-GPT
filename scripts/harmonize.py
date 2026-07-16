"""Harmonise a melody that lives in a .mid file.

Tonnetz version: detects the melody's key via Krumhansl-Schmuckler,
runs the model, then renders output chords in the detected key.

Example:

    python scripts/harmonize_midi.py \\
        --midi path/to/melody.mid \\
        --time-signature 4/4 \\
        --num-bars 16 \\
        --temperature 1.0 \\
        --top-k 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mido
import torch
import torch.nn.functional as F

from src.chord_vocab import CHORD_VOCAB_SIZE, chord_label, decode_chord
from src.key_detector import detect_key, key_to_str, note_name_to_pitch_class
from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    CHORD_VOCAB_END,
    frames_per_bar_for_meter,
    is_chord_token,
    song_to_unrolled_sequence,
)
from src.model import ChordGPT, GPTConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate chord progression from a MIDI melody."
    )
    p.add_argument("--midi", required=True, help="Path to .mid file")
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt",
                   help="Pre-trained model checkpoint. Default is the "
                        "Tonnetz-relative model on the tonnetz-embedding "
                        "branch. On the main branch, the equivalent is "
                        "checkpoints/best.pt.")
    p.add_argument("--time-signature", default="auto",
                   help="'auto' uses the first time_signature meta in the MIDI file. "
                        "Alternatively specify as 'num/den', e.g. '4/4' or '3/4'.")
    p.add_argument("--num-bars", type=int, default=0,
                   help="0 = auto from melody length (rounded down)")
    p.add_argument("--chords-per-bar", type=int, default=2, choices=(1, 2, 3, 4),
                   help="How many chord symbols to emit per bar. "
                        "1 = one chord per bar (whole-bar). "
                        "2 = two chords per bar (one per half). "
                        "3 = three per bar (one per third; e.g. 3/4 with "
                        "1 chord per beat). "
                        "4 = four per bar (e.g. 4/4 with 1 chord per beat). "
                        "Default 2. The value must divide the bar's frame "
                        "count (so each segment covers an equal number of "
                        "model frames); the script errors out otherwise. "
                        "The model's frame grid is unaffected; this only "
                        "changes how chord tokens are grouped when rendering "
                        "the output MIDI.")
    p.add_argument("--track-index", type=int, default=0,
                   help="Which track to read the melody from (0-indexed)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=40)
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
    p.add_argument("--write-midi", action="store_true", default=True)
    p.add_argument("--no-write-midi", dest="write_midi", action="store_false")
    p.add_argument("--output", default=None,
                   help="Output path. Default: <input>_harmonized.mid next to --midi.")
    return p.parse_args()


def parse_time_signature(s: str) -> tuple[int, int]:
    """Parse '4/4' -> (4, 4). Raises on bad input."""
    try:
        num, den = s.split("/")
        return int(num), int(den)
    except Exception as exc:
        raise SystemExit(f"--time-signature must look like '4/4' or '6/8': {exc}")


def pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_input_sequence(
    pitches_per_beat: list[int],
    beats_per_bar: int,
    num_bars: int,
    tonic_pitch_class: int,
    beat_unit: int = 4,
) -> list[int]:
    """Build a sequence from melody samples spaced one quarter note apart."""
    melody_notes = []
    for i, pitch in enumerate(pitches_per_beat):
        if pitch < 0:
            continue
        melody_notes.append({
            "onset": float(i),
            "offset": float(i + 1),
            "octave": 0,
            "pitch_class": int(pitch) % 12,
        })

    total_quarter_beats = len(pitches_per_beat)
    placeholder_harmony = [{
        "onset": 0.0,
        "offset": float(total_quarter_beats),
        "root_pitch_class": tonic_pitch_class,
        "root_position_intervals": [4, 3],
        "inversion": 0,
    }]
    return song_to_unrolled_sequence(
        melody_notes,
        placeholder_harmony,
        total_quarter_beats,
        tonic_pitch_class=tonic_pitch_class,
        frames_per_bar=frames_per_bar_for_meter(beats_per_bar, beat_unit),
    )


def quarter_beats_per_bar(beats_per_bar: int, beat_unit: int) -> float:
    """Return a bar's duration in MIDI quarter-note beats."""
    return beats_per_bar * 4 / beat_unit


@torch.no_grad()
def generate_melody_conditioned(
    model: ChordGPT,
    input_seq: list[int],
    *,
    device: torch.device,
    temperature: float = 0.8,
    top_k: int | None = 20,
    chord_token_offset: int = CHORD_TOKEN_OFFSET,
    chord_vocab_end: int = CHORD_VOCAB_END,
) -> list[int]:
    """Replace chord placeholders autoregressively while preserving melody."""
    if not 0 <= chord_token_offset < chord_vocab_end <= model.config.vocab_size:
        raise ValueError(
            "invalid chord vocabulary slice: "
            f"[{chord_token_offset}, {chord_vocab_end}) for vocab "
            f"size {model.config.vocab_size}"
        )

    out = list(input_seq)
    chord_positions = [
        chord_token_offset <= token < chord_vocab_end for token in input_seq
    ]
    for pos, is_chord_position in enumerate(chord_positions):
        if not is_chord_position:
            continue
        start = max(0, pos - model.config.block_size)
        idx = torch.tensor([out[start:pos]], dtype=torch.long, device=device)
        if idx.size(1) == 0:
            continue

        logits, _ = model(idx)
        chord_logits = logits[:, -1, chord_token_offset:chord_vocab_end].clone()
        chord_logits /= max(temperature, 1e-5)
        if top_k is not None and top_k < chord_logits.size(-1):
            values, _ = torch.topk(chord_logits, top_k)
            chord_logits[chord_logits < values[:, [-1]]] = float("-inf")
        probs = F.softmax(chord_logits, dim=-1)
        chord_id = int(torch.multinomial(probs, num_samples=1).item())
        out[pos] = chord_token_offset + chord_id
    return out


def load_melody_mido(
    path: Path,
    track_index: int,
) -> tuple[list[int], int, list[float], list[int], list[float]]:
    """Read a MIDI file with mido.

    Returns (pitches_per_beat, total_beats, durations_per_beat,
             raw_pitches, raw_durations).

    pitches_per_beat[i] == -1 marks a rest; used to build the
    frame-aligned input sequence for the model (one entry per beat).

    raw_pitches / raw_durations give each note-on a duration-weighted
    entry (sum of durations == total_beats in the file). Used by K-S
    key detection so a sustained note contributes its full duration to
    the pitch-class histogram instead of being split into 1-beat
    slices.
    """
    mid = mido.MidiFile(str(path))
    if track_index >= len(mid.tracks):
        raise SystemExit(
            f"--track-index {track_index} out of range; file has {len(mid.tracks)} tracks"
        )
    track = mid.tracks[track_index]

    tpb = mid.ticks_per_beat
    if tpb <= 0:
        raise SystemExit(f"MIDI has invalid ticks_per_beat: {tpb}")

    # Walk track collecting (start, end, pitch) tuples per note.
    abs_t = 0
    active_notes: dict[int, int] = {}    # pitch -> abs_start_ticks
    note_spans: list[tuple[int, int, int]] = []   # (start_ticks, end_ticks, pitch)
    for msg in track:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active_notes[msg.note] = abs_t
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active_notes:
                note_spans.append((active_notes[msg.note], abs_t, msg.note))
                del active_notes[msg.note]
    for pitch, start in active_notes.items():
        note_spans.append((start, abs_t, pitch))

    if not note_spans:
        raise SystemExit(f"track {track_index} has no notes")

    total_ticks = max(end for _, end, _ in note_spans)
    total_beats = max(1, (total_ticks + tpb - 1) // tpb)

    # For each beat, pick the latest-starting note covering the beat start.
    pitches: list[int] = []
    durations: list[float] = []
    for beat in range(total_beats):
        b_start = beat * tpb
        b_end = b_start + tpb
        active_at = [
            (pitch, start_t, end_t) for (start_t, end_t, pitch) in note_spans
            if start_t <= b_start < end_t
        ]
        if not active_at:
            pitches.append(-1)
            durations.append(0.0)  # rest contributes no weight
        else:
            # Latest-starting note, highest pitch as tiebreaker
            active_at.sort(key=lambda ps: (ps[1], -ps[0]))
            pitch, start_t, end_t = active_at[0]
            pitches.append(pitch)
            # Duration clipped to the beat; ensures durations[i] <= 1.0
            # for each beat. This gives a proper per-beat weight.
            durations.append((min(end_t, b_end) - b_start) / tpb)

    # Raw (note-on centric) pitches and durations for K-S key detection.
    # A sustained note contributes its full duration to the histogram,
    # not 1 beat per active beat.
    raw_pitches: list[int] = []
    raw_durations: list[float] = []
    for start_t, end_t, pitch in note_spans:
        raw_pitches.append(pitch)
        raw_durations.append((end_t - start_t) / tpb)

    return pitches, total_beats, durations, raw_pitches, raw_durations


def _read_time_signature(path: Path) -> tuple[int | None, int | None]:
    """Read the first time_signature meta from the MIDI file. Returns
    (None, None) if not found.
    """
    mid = mido.MidiFile(str(path))
    for track in mid.tracks:
        for msg in track:
            if msg.is_meta and msg.type == "time_signature":
                return int(msg.numerator), int(msg.denominator)
    return None, None


def main() -> None:
    args = parse_args()
    midi_path = Path(args.midi)
    if not midi_path.exists():
        raise SystemExit(f"--midi {midi_path} not found")

    if args.time_signature.lower() == "auto":
        bp, bu = _read_time_signature(midi_path)
        if bp is None:
            bp, bu = 4, 4
            print("[harmonize-midi] no time_signature meta in MIDI; "
                  f"defaulting to {bp}/{bu}")
        beats_per_bar, beat_unit = bp, bu
    else:
        beats_per_bar, beat_unit = parse_time_signature(args.time_signature)

    if beat_unit not in (4, 8):
        print(f"warning: beat-unit {beat_unit} unusual; assuming 16th-note grid")

    pitches, total_beats, durations, raw_pitches, raw_durations = load_melody_mido(
        midi_path, track_index=args.track_index
    )
    bar_quarters = quarter_beats_per_bar(beats_per_bar, beat_unit)
    full_bars = max(1, int((total_beats + bar_quarters - 1e-9) // bar_quarters))
    if full_bars * bar_quarters < total_beats:
        full_bars += 1

    if args.num_bars > 0:
        target_beats = int(round(args.num_bars * bar_quarters))
    else:
        target_beats = int(round(full_bars * bar_quarters))

    if len(pitches) < target_beats:
        if args.num_bars > full_bars:
            print(
                f"[harmonize-midi] note: --num-bars {args.num_bars} extends "
                f"past the melody's natural {full_bars} bars; the trailing "
                f"{args.num_bars - full_bars} bars will be padded with rests, "
                f"and the generated chord track will cover all {args.num_bars} "
                f"bars (not just the original melody)."
            )
        pitches = pitches + [-1] * (target_beats - len(pitches))
        durations = durations + [0.0] * (target_beats - len(durations))
    elif len(pitches) > target_beats:
        pitches = pitches[:target_beats]
        durations = durations[:target_beats]

    print(f"[harmonize-midi] {midi_path}")
    print(f"[harmonize-midi] time signature {beats_per_bar}/{beat_unit}")
    print(
        f"[harmonize-midi] melody: {len(pitches)} beats "
        f"= {len(pitches) / bar_quarters:.0f} bars"
    )

    # Detect key from the user's melody. We pass the raw note-on
    # pitches + durations (one entry per note-on, weighted by its full
    # duration) rather than the per-beat slices, so a sustained note
    # contributes its full duration to the K-S histogram.
    if args.key is not None:
        tonic = note_name_to_pitch_class(args.key)
        mode = args.mod
        print(f"[harmonize-midi] using manual key: {key_to_str(tonic, mode)}")
    else:
        tonic, mode, corr = detect_key(raw_pitches, raw_durations)
        print(f"[harmonize-midi] detected key: {key_to_str(tonic, mode)} "
              f"(correlation {corr:.3f})")

    input_seq = build_input_sequence(
        pitches, beats_per_bar=beats_per_bar,
        num_bars=max(1, int(round(len(pitches) / bar_quarters))),
        tonic_pitch_class=tonic, beat_unit=beat_unit,
    )

    device = pick_device(args.device)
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

    frames_per_bar = frames_per_bar_for_meter(beats_per_bar, beat_unit)
    chord_tokens = [t for t in output_seq if is_chord_token(t)]
    # Display count should mirror what we'll write to MIDI: capped at
    # the melody's natural bar count, otherwise 6/8 input would show
    # 2× the bars because the model's frame grid expands the sequence.
    melody_bars = max(1, int(round(len(pitches) / bar_quarters)))
    bar_count = max(1, min(len(chord_tokens) // frames_per_bar, melody_bars))

    print()
    print("=== Melody (first 32 beats shown) ===")
    print(
        "  pitches: "
        + " ".join(f"{('r' if p < 0 else str(p)):>3}" for p in pitches[:32])
        + (" ..." if len(pitches) > 32 else "")
    )
    print()
    print(f"=== Generated chords ({bar_count} bars) ===")
    by_bar = [chord_tokens[i * frames_per_bar:(i + 1) * frames_per_bar]
              for i in range(bar_count)]
    for bar_idx, bar_tokens in enumerate(by_bar, 1):
        labels = []
        for t in bar_tokens:
            token_id = t - CHORD_TOKEN_OFFSET
            if 0 <= token_id < CHORD_VOCAB_SIZE:
                labels.append(chord_label(token_id, scale_pitch=tonic))
            else:
                labels.append(f"<bad:{token_id}>")
        unique = sorted(set(labels))
        if len(unique) <= 4:
            print(f"  bar {bar_idx:>2}: {unique}")
        else:
            print(
                f"  bar {bar_idx:>2}: {labels[0]} ... {labels[-1]} "
                f"({len(unique)} unique across 16 frames)"
            )

    # ---- MIDI round-trip output ---------------------------------------------
    if args.write_midi:
        out_path = (
            Path(args.output) if args.output
            else midi_path.with_name(midi_path.stem + "_harmonized.mid")
        )
        write_harmonized_midi(
            midi_in=str(midi_path),
            out_path=str(out_path),
            pitches=pitches,
            chord_tokens=chord_tokens,
            beats_per_bar=beats_per_bar,
            frames_per_bar=frames_per_bar,
            num_melody_bars=melody_bars,
            chords_per_bar=args.chords_per_bar,
            tonic_pitch_class=tonic,
            beat_unit=beat_unit,
        )
        print(f"\n[harmonize-midi] wrote {out_path} "
              f"(2 tracks: melody + generated chords in {key_to_str(tonic, mode)})")


def write_harmonized_midi(
    midi_in: str,
    out_path: str,
    pitches: list[int],
    chord_tokens: list[int],
    beats_per_bar: int,
    frames_per_bar: int,
    *,
    num_melody_bars: int,
    chords_per_bar: int = 2,
    tonic_pitch_class: int,
    beat_unit: int = 4,
) -> None:
    """Render a 2-track MIDI: user's melody + generated chord progression.

    `tonic_pitch_class` is added to each chord's relative root to give
    the absolute pitch class in the user's detected key.

    `num_melody_bars` caps the rendered chord bars to the melody's bar
    count. The model's frame grid (which can be wider than the melody
    in 6/8 because of how `frames_per_beat` is applied) still emits
    extra trailing chord tokens, but we discard them so the chord
    track matches the melody's length beat-for-beat.

    `chords_per_bar` controls the resolution of the rendered chord
    track. Must divide `frames_per_bar` so each segment covers an equal
    number of model frames, and divide `beats_per_bar * tpb` so MIDI
    ticks line up cleanly. Typical values: 1 (whole-bar), 2 (half),
    3 (one per beat in 3/4), 4 (one per beat in 4/4).
    """
    if chords_per_bar < 1:
        raise ValueError(f"chords_per_bar must be >= 1, got {chords_per_bar}")
    if frames_per_bar % chords_per_bar != 0:
        raise ValueError(
            f"chords_per_bar={chords_per_bar} must divide "
            f"frames_per_bar={frames_per_bar} for the current time "
            f"signature (allowed divisors: "
            f"{[d for d in (1,2,3,4,6,8,12,16) if frames_per_bar % d == 0]})"
        )

    import musicpy

    src = mido.MidiFile(midi_in)
    tpb = src.ticks_per_beat
    if tpb <= 0:
        tpb = 480

    out = mido.MidiFile(type=1, ticks_per_beat=tpb)

    # ---- Track 1: melody, copied verbatim from input -----------------------
    melody_track = mido.MidiTrack()
    out.tracks.append(melody_track)
    for src_track in src.tracks:
        for msg in src_track:
            if msg.is_meta and msg.type in ("set_tempo", "time_signature", "key_signature"):
                melody_track.append(msg.copy(time=0))
                break
    if src.tracks:
        for msg in src.tracks[0]:
            melody_track.append(msg.copy())

    # ---- Track 2: chord progression (in detected key) ---------------------
    chord_track = mido.MidiTrack()
    chord_track.name = "Chords (generated)"
    out.tracks.append(chord_track)

    # Cap rendered bars to the melody's bar count so the chord track
    # doesn't outrun the melody (matters in 6/8 where the model's
    # frame grid is denser than the user's).
    max_token_bars = max(1, len(chord_tokens) // frames_per_bar)
    num_bars = max(1, min(max_token_bars, num_melody_bars))

    # Per-segment span. Validated above: frames_per_bar is divisible by
    # chords_per_bar, so segment_frames is exact. ticks_per_segment
    # also lines up cleanly because beats_per_bar * tpb is the same
    # total in either unit.
    segment_frames = frames_per_bar // chords_per_bar
    ticks_per_bar = beats_per_bar * tpb * 4 // beat_unit
    if beats_per_bar * tpb * 4 % beat_unit != 0:
        raise ValueError("time signature does not align to integer MIDI ticks")
    ticks_per_segment = ticks_per_bar // chords_per_bar
    if ticks_per_bar % chords_per_bar != 0:
        raise ValueError(
            f"chords_per_bar={chords_per_bar} does not divide "
            f"ticks_per_bar={ticks_per_bar}; cannot align "
            f"MIDI tick boundaries."
        )

    # Build the (segment_start, segment_end, frame_offset, frame_span)
    # plan for each bar. segments_per_bar[i] is a list of segments in
    # bar i; each segment is (start_tick, end_tick, frame_offset, frame_span).
    segments_per_bar: list[list[tuple[int, int, int, int]]] = []
    for bar_idx in range(num_bars):
        bar_start_tick = bar_idx * ticks_per_bar
        bar_segments = []
        for s in range(chords_per_bar):
            seg_start = bar_start_tick + s * ticks_per_segment
            seg_end = seg_start + ticks_per_segment
            frame_off = s * segment_frames
            bar_segments.append((seg_start, seg_end, frame_off, segment_frames))
        segments_per_bar.append(bar_segments)

    prev_time = 0
    for bar_idx in range(num_bars):
        for segment_start, segment_end, frame_off, frame_span in (
            segments_per_bar[bar_idx]
        ):
            chord_id = None
            for t in chord_tokens[
                bar_idx * frames_per_bar + frame_off
                : bar_idx * frames_per_bar + frame_off + frame_span
            ]:
                cid = t - CHORD_TOKEN_OFFSET
                if 0 <= cid < CHORD_VOCAB_SIZE:
                    chord_id = cid
                    break
            if chord_id is None:
                continue

            # Decode: get the musicpy.chord object with absolute pitches.
            _, _, ch_object = decode_chord(
                chord_id, scale_pitch=tonic_pitch_class,
            )
            notes_midi = [n.degree for n in ch_object.notes]

            for num in notes_midi:
                on = mido.Message('note_on', note=num, velocity=64,
                                  time=segment_start - prev_time)
                prev_time = segment_start
                chord_track.append(on)
            for num in notes_midi:
                off = mido.Message('note_off', note=num, velocity=64,
                                   time=segment_end - prev_time)
                prev_time = segment_end
                chord_track.append(off)

    out.save(out_path)


if __name__ == "__main__":
    main()
