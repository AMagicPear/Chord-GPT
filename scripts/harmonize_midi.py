"""Harmonise a melody that lives in a .mid file.

Reads the first non-empty track of the given MIDI file, quantises the
notes to a 16th-note grid, then feeds them through the same
melody-conditioned generation pipeline as ``scripts/harmonize.py``.

Requires ``mido`` (already in ``requirements.txt``):

    uv pip install mido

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

import scripts.harmonize as _harmonize_mod
from src.chord_vocab import decode_chord
from src.melody_parser import (
    CHORD_TOKEN_OFFSET,
    is_chord_token,
)
from src.model import ChordGPT, GPTConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate chord progression from a MIDI melody."
    )
    p.add_argument("--midi", required=True, help="Path to .mid file")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--time-signature", default="auto",
                   help="'auto' uses the first time_signature meta in the MIDI file. "
                        "Alternatively specify as 'num/den', e.g. '4/4' or '3/4'. "
                        "Note: the released checkpoint is 4/4-only; non-4/4 "
                        "inference will work but quality may suffer.")
    p.add_argument("--num-bars", type=int, default=0,
                   help="0 = auto from melody length (rounded down)")
    p.add_argument("--track-index", type=int, default=0,
                   help="Which track to read the melody from (0-indexed)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--write-midi", action="store_true", default=True,
                   help="Write the harmonised progression (melody + chord tracks) "
                        "as a .mid file next to the input. Use --no-write-midi to skip.")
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


def load_melody_mido(
    path: Path,
    track_index: int,
) -> tuple[list[int], int]:
    """Read a MIDI file with mido. Return (pitches_per_beat, total_beats).

    pitches_per_beat[i] == -1 marks a rest.
    Each note is recorded as the highest currently-sounding note in its
    active range (a pragmatic monophonic assumption). Overlapping notes
    of the same pitch that start earlier and continue are ignored.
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

    # Walk track converting delta-time -> absolute-time; collect note-ons
    abs_t = 0
    active: dict[int, int] = {}        # pitch -> abs_start_time (ticks)
    note_events: list[tuple[int, int]] = []   # (abs_end_ticks, pitch)

    for msg in track:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            # If same pitch already active, close it first
            if msg.note in active:
                note_events.append((abs_t, msg.note))
            active[msg.note] = abs_t
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                note_events.append((abs_t, msg.note))
                del active[msg.note]

    # Close any still-active notes at the track end
    for pitch, start in active.items():
        note_events.append((abs_t, pitch))

    if not note_events:
        raise SystemExit(f"track {track_index} has no notes")

    total_ticks = max(end for end, _ in note_events)
    total_beats = max(1, (total_ticks + tpb - 1) // tpb)

    # For each beat, pick the note that started last (or is still sounding)
    pitches: list[int] = []
    for beat in range(total_beats):
        beat_start = beat * tpb
        beat_end = (beat + 1) * tpb
        # Find notes whose [start, end) covers beat_start
        # We'll iterate over the events list to find start times
        matching = []
        for end_t, pitch in note_events:
            # Find the matching start time for this pitch's note
            # We need to find the note that ends at end_t
            # Use a separate start map
            pass
        pitches.append(_pick_pitch_at(beat_start, beat_end))

    # Compute start times for each note for accurate picking
    pitch_by_pitch_at_beat: dict[tuple[int, int], int] = {}
    # Process again: track active notes per beat
    active_start: dict[int, int] = {}   # pitch -> abs_start
    pitch_at_beat: dict[int, int] = {}  # beat -> current highest pitch
    abs_t = 0
    for msg in track:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active_start[msg.note] = abs_t
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active_start:
                del active_start[msg.note]

    # Simpler: for each beat, scan and pick the note whose start <= beat < end
    # We have end times in note_events; rebuild full list of (start, end, pitch)
    # Re-iterate:
    abs_t = 0
    active_notes: dict[int, int] = {}   # pitch -> abs_start_ticks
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

    # Now for each beat, pick the highest-pitched note covering beat_start
    pitches = []
    for beat in range(total_beats):
        b_start = beat * tpb
        # A note covers beat b if start <= b_start and end > b_start
        active_at = [
            (pitch, start_t) for (start_t, end_t, pitch) in note_spans
            if start_t <= b_start < end_t
        ]
        if not active_at:
            pitches.append(-1)
        else:
            # Pick the latest-starting note (most recently struck note)
            active_at.sort(key=lambda ps: (ps[1], -ps[0]))  # later start, higher pitch tiebreak
            pitches.append(active_at[0][0])

    return pitches, total_beats


def _pick_pitch_at(start_ticks: int, end_ticks: int) -> int:
    """Placeholder; real picking happens in load_melody_mido above."""
    return -1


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

    # If time-signature=auto, read it from the MIDI meta. Track-level meta
    # sometimes lags behind track data in delta time, so iterate the whole
    # file once.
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

    midi_path = Path(args.midi)
    if not midi_path.exists():
        raise SystemExit(f"--midi {midi_path} not found")

    # If time-signature=auto, read it from the MIDI meta. Track-level meta
    # sometimes lags behind track data in delta time, so iterate the whole
    # file once.
    if args.time_signature.lower() == "auto":
        bp, bu = _read_time_signature(midi_path)
        if bp is None:
            bp, bu = 4, 4
            print("[harmonize-midi] no time_signature meta in MIDI; "
                  f"defaulting to {bp}/{bu}")
        beats_per_bar, beat_unit = bp, bu
    else:
        beats_per_bar, beat_unit = parse_time_signature(args.time_signature)

    pitches, total_beats = load_melody_mido(
        midi_path, track_index=args.track_index
    )
    full_bars = max(1, (total_beats + beats_per_bar - 1) // beats_per_bar)

    if args.num_bars > 0:
        target_beats = args.num_bars * beats_per_bar
    else:
        target_beats = full_bars * beats_per_bar

    if len(pitches) < target_beats:
        pitches = pitches + [-1] * (target_beats - len(pitches))
    elif len(pitches) > target_beats:
        pitches = pitches[:target_beats]

    print(f"[harmonize-midi] {midi_path}")
    print(f"[harmonize-midi] time signature {beats_per_bar}/{beat_unit}")
    print(
        f"[harmonize-midi] melody: {len(pitches)} beats "
        f"= {len(pitches) // beats_per_bar} bars"
    )

    input_seq = _harmonize_mod.build_input_sequence(
        pitches, beats_per_bar=beats_per_bar, beat_unit=beat_unit,
        num_bars=len(pitches) // beats_per_bar,
    )

    device = _harmonize_mod.pick_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = ChordGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    torch.manual_seed(args.seed)
    output_seq = _harmonize_mod.generate_melody_conditioned(
        model, input_seq, device=device,
        temperature=args.temperature, top_k=args.top_k,
    )

    chord_tokens = [t for t in output_seq if is_chord_token(t)]
    bar_count = len(chord_tokens) // 16

    print()
    print("=== Melody (first 32 beats shown) ===")
    print(
        "  pitches: "
        + " ".join(f"{('r' if p < 0 else str(p)):>3}" for p in pitches[:32])
        + (" ..." if len(pitches) > 32 else "")
    )
    print()
    print(f"=== Generated chords ({bar_count} bars) ===")
    by_bar = [chord_tokens[i * 16:(i + 1) * 16] for i in range(bar_count)]
    for bar_idx, bar_tokens in enumerate(by_bar, 1):
        labels = [_harmonize_mod.chord_token_label(t) for t in bar_tokens]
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
        )
        print(f"\n[harmonize-midi] wrote {out_path} "
              f"(2 tracks: melody + generated chords)")


def write_harmonized_midi(
    midi_in: str,
    out_path: str,
    pitches: list[int],
    chord_tokens: list[int],
    beats_per_bar: int,
) -> None:
    """Render a 2-track MIDI: user's melody + generated chord progression.

    Pitch transforms are in *relative* key (Hooktheory uses relative pitch),
    so we choose an arbitrary tonic of C4 and translate pitch_class offsets.
    The chord track inserts chord events at each bar boundary using the
    1140-class decode logic.
    """
    import mido
    import musicpy
    import musicpy.algorithms as algs

    src = mido.MidiFile(midi_in)
    tpb = src.ticks_per_beat
    if tpb <= 0:
        tpb = 480

    out = mido.MidiFile(type=1, ticks_per_beat=tpb)

    # ---- Track 1: melody, copied verbatim from input -----------------------
    melody_track = mido.MidiTrack()
    out.tracks.append(melody_track)
    # Carry over tempo + time signature meta from the source if present
    for src_track in src.tracks:
        for msg in src_track:
            if msg.is_meta and msg.type in ("set_tempo", "time_signature", "key_signature"):
                melody_track.append(msg.copy(time=0))
                break  # only first occurrence
    # Replay the source's first track messages (assume the user has a melody there).
    if src.tracks:
        for msg in src.tracks[0]:
            melody_track.append(msg.copy())

    # ---- Track 2: chord progression ---------------------------------------
    chord_track = mido.MidiTrack()
    chord_track.name = "Chords (generated)"
    out.tracks.append(chord_track)

    prev_time = 0   # cumulative tick cursor across the chord track

    # Convert each chord token into a musicpy chord, slice to its best voicing,
    # then emit one chord per bar at the bar boundary.
    for bar_idx in range(len(chord_tokens) // 16):
        # Take the most-common chord in this bar's frames (16 frames/bar)
        from collections import Counter
        bar_label_counts = Counter(
            _harmonize_mod.chord_token_label(t)
            for t in chord_tokens[bar_idx * 16:(bar_idx + 1) * 16]
        )
        label = bar_label_counts.most_common(1)[0][0]

        # Reconstruct musicpy chord name: e.g. "Gmajor" -> musicpy.chord('G4', 'B4', 'D4', ...)
        # musicpy uses 'maj' for major. We re-build from chord id:
        from src.chord_vocab import decode_chord
        from src.melody_parser import is_chord_token, CHORD_TOKEN_OFFSET
        chord_id = None
        for t in chord_tokens[bar_idx * 16:(bar_idx + 1) * 16]:
            if is_chord_token(t):
                chord_id = t - CHORD_TOKEN_OFFSET
                break
        if chord_id is None:
            continue
        # decode_chord returns (root_pitch_class, musicpy.chord) where the chord
        # is already transposed to the correct relative pitch (built from
        # synthetic C then up(root_pitch)). Use n.degree for MIDI number.
        _, ch_object = decode_chord(chord_id)
        notes_midi = [n.degree for n in ch_object.notes]

        # Emit each note-on at the bar boundary, then note-off at bar end.
        bar_start_tick = bar_idx * beats_per_bar * tpb
        bar_end_tick = (bar_idx + 1) * beats_per_bar * tpb
        for num in notes_midi:
            on = mido.Message('note_on', note=num, velocity=64,
                              time=bar_start_tick - prev_time)
            prev_time = bar_start_tick
            chord_track.append(on)
        for num in notes_midi:
            off = mido.Message('note_off', note=num, velocity=64,
                               time=bar_end_tick - prev_time)
            prev_time = bar_end_tick
            chord_track.append(off)

    out.save(out_path)


if __name__ == "__main__":
    main()