"""Parse Hooktheory melody + harmony into aligned (melody, chord) frame pairs.

Tonnetz version: works in relative pitch, anchored to each song's tonic.

Frame rate: one frame per 16th note (16 frames/bar in 4/4, 12 in 3/4 or
6/8 at this grid). At each frame we emit a melody token and a chord
token, pairing into the unified single-sequence vocabulary the model
trains on.

Both melody and chord are RELATIVE to the song's tonic. Hooktheory stores
absolute MIDI pitch classes for melody `pitch_class` and chord
`root_pitch_class`; we subtract the tonic during sequence building so
that the model sees a key-agnostic representation.
"""

from __future__ import annotations

from typing import Optional

from .chord_vocab import encode_chord
from .tonnetz import CHORD_VOCAB_SIZE, NUM_QUALITIES


# ---------------------------------------------------------------------------
# Vocab layout
# ---------------------------------------------------------------------------
# Indices 0..2   : special tokens
# Indices 3..130 : melody tokens (1 MEL_REST + 60 (octave, pc) + 67 reserved)
# Indices 131..131+CHORD_VOCAB_SIZE-1 : chord tokens (1040 Tonnetz positions)
# Final index    : PAD
# ---------------------------------------------------------------------------
BOS_TOKEN: int = 0
EOS_TOKEN: int = 1
BAR_TOKEN: int = 2

MEL_REST: int = 3                       # rest at this 16th-note frame
MELODY_TOKEN_OFFSET: int = 4             # first (octave, pc) melody token
MELODY_OCTAVE_MIN: int = -2
MELODY_OCTAVE_MAX: int = 2
MELODY_VOCAB_END: int = MELODY_TOKEN_OFFSET + (MELODY_OCTAVE_MAX - MELODY_OCTAVE_MIN + 1) * 12

CHORD_TOKEN_OFFSET: int = MELODY_VOCAB_END
CHORD_VOCAB_SIZE: int = CHORD_VOCAB_SIZE  # from tonnetz.py: 1040
CHORD_VOCAB_END: int = CHORD_TOKEN_OFFSET + CHORD_VOCAB_SIZE

PAD_TOKEN: int = CHORD_VOCAB_END
VOCAB_SIZE: int = PAD_TOKEN + 1


# ---------------------------------------------------------------------------
# Grid constants
# ---------------------------------------------------------------------------
FRAMES_PER_BEAT: int = 4
FRAMES_PER_BAR: int = 16                 # 4/4 default; computed dynamically otherwise


# ---------------------------------------------------------------------------
# Melody token encoding (relative pitch)
# ---------------------------------------------------------------------------
def melody_token(octave: int, pitch_class: int) -> int:
    """Encode a (octave_offset, relative_pitch_class) pair as a token.

    octave: offset from song tonic's octave, in [-2, +2].
    pitch_class: offset from song tonic, in [0, 12).

    Out-of-range values collapse to MEL_REST (a small acceptable error
    given ≤0.1% of melody notes land outside these ranges).
    """
    if not (MELODY_OCTAVE_MIN <= octave <= MELODY_OCTAVE_MAX):
        return MEL_REST
    if not (0 <= pitch_class < 12):
        return MEL_REST
    return (
        MELODY_TOKEN_OFFSET
        + (octave - MELODY_OCTAVE_MIN) * 12
        + pitch_class
    )


def is_melody_token(token: int) -> bool:
    return 3 <= token < MELODY_VOCAB_END


def is_chord_token(token: int) -> bool:
    return CHORD_TOKEN_OFFSET <= token < CHORD_VOCAB_END


# ---------------------------------------------------------------------------
# Time grid helpers
# ---------------------------------------------------------------------------
def _beat_to_frame(beat: float, frames_per_beat: int) -> int:
    """Convert a beat value to a frame index, rounding down."""
    return int(beat * frames_per_beat)


def frames_per_bar_for_meter(beats_per_bar: int, beat_unit: int = 4) -> int:
    """Compute the number of 16th-note frames per bar for a given meter.

    beat_unit: the denominator of the time signature (4 = quarter, 8 = eighth).
    Each beat_unit receives FRAMES_PER_BEAT frames (where FRAMES_PER_BEAT
    counts frames per *quarter* note regardless of beat_unit).

    So:
      4/4 → beats_per_bar=4, beat_unit=4 → 4 * 4 = 16 frames/bar
      3/4 → beats_per_bar=3, beat_unit=4 → 3 * 4 = 12 frames/bar
      6/8 → beats_per_bar=6, beat_unit=8 → 6 * 2 = 12 frames/bar (because
            an eighth note gets half as many frames as a quarter note)
    """
    if beat_unit == 4:
        return beats_per_bar * FRAMES_PER_BEAT
    elif beat_unit == 8:
        # Each eighth note = FRAMES_PER_BEAT / 2 frames
        return beats_per_bar * (FRAMES_PER_BEAT // 2)
    else:
        raise ValueError(f"unsupported beat_unit: {beat_unit}")


# ---------------------------------------------------------------------------
# Frame-level sequence builder
# ---------------------------------------------------------------------------
def align_song_to_frames(
    melody: list[dict],
    chords: list[dict],
    total_beats: int,
    tonic_pitch_class: int,
    frames_per_beat: int = FRAMES_PER_BEAT,
) -> list[tuple[int, Optional[int]]]:
    """Build the per-frame aligned sequence for one song, RELATIVE to tonic.

    Each output entry is `(melody_token, chord_token)` for one 16th-note
    frame. `chord_token` is `None` for frames that no chord covers.

    Melody note handling: if a note's `onset`/`offset` overlap a frame,
    the frame takes that note's token. We don't support overlapping notes
    in the same voice.

    Chord handling: `onset`/`offset` are in beats. A chord whose beat
    range covers a frame emits that chord's Tonnetz token (relative) at
    every frame within the range.
    """
    if frames_per_beat <= 0:
        raise ValueError("frames_per_beat must be positive")
    total_frames = max(1, _beat_to_frame(total_beats, frames_per_beat))

    # 1) Melody: at each frame, find the most recent active note.
    melody_at_frame = [MEL_REST] * total_frames
    for note in melody:
        # Convert absolute pitch class to relative (offset from tonic).
        absolute_pc = note.get("pitch_class", 0)
        relative_pc = (absolute_pc - tonic_pitch_class) % 12
        # Octave is already relative in Hooktheory (offset from tonic octave).
        octave = note.get("octave", 0)
        onset_frame = _beat_to_frame(note["onset"], frames_per_beat)
        offset_frame = _beat_to_frame(note["offset"], frames_per_beat)
        if offset_frame <= onset_frame:
            offset_frame = onset_frame + 1   # zero-duration safety
        token = melody_token(octave, relative_pc)
        for f in range(
            max(0, onset_frame),
            min(total_frames, offset_frame),
        ):
            melody_at_frame[f] = token

    # 2) Chord: at each frame, find which chord covers it.
    chord_at_frame: list[Optional[int]] = [None] * total_frames
    for chord in chords:
        onset_frame = _beat_to_frame(chord["onset"], frames_per_beat)
        offset_frame = _beat_to_frame(chord["offset"], frames_per_beat)
        if offset_frame <= onset_frame:
            offset_frame = onset_frame + 1
        token = encode_chord(chord, tonic_pitch_class)
        if token is None:
            continue                            # skip unrecognised chord shapes
        for f in range(
            max(0, onset_frame),
            min(total_frames, offset_frame),
        ):
            chord_at_frame[f] = token

    return list(zip(melody_at_frame, chord_at_frame))


def song_to_unrolled_sequence(
    melody: list[dict],
    chords: list[dict],
    total_beats: int,
    tonic_pitch_class: int,
    *,
    frames_per_bar: int = FRAMES_PER_BAR,
    frames_per_beat: int = FRAMES_PER_BEAT,
) -> list[int]:
    """Build the full interleaved token sequence for training.

    Layout:
        [BOS]
        (frames of bar 0)
        [BAR]
        (frames of bar 1)
        [BAR]
        ...
        (frames of last bar)
        [EOS]

    Within each bar, frames are emitted as paired (melody, chord) tokens:
    melody first, then chord for that frame. The model learns that even
    positions within a bar are melody (observed), odd positions are chord
    (to predict).
    """
    if frames_per_bar <= 0:
        raise ValueError("frames_per_bar must be positive")
    aligned = align_song_to_frames(
        melody, chords, total_beats,
        tonic_pitch_class=tonic_pitch_class,
        frames_per_beat=frames_per_beat,
    )
    sequence: list[int] = [BOS_TOKEN]

    frame_idx = 0
    total_frames = len(aligned)
    while frame_idx < total_frames:
        end = min(frame_idx + frames_per_bar, total_frames)
        for mel, chord in aligned[frame_idx:end]:
            sequence.append(mel)
            if chord is None:
                sequence.append(MEL_REST)   # no-chord fallback
            else:
                sequence.append(chord + CHORD_TOKEN_OFFSET)
        frame_idx = end
        if frame_idx < total_frames:
            sequence.append(BAR_TOKEN)
    sequence.append(EOS_TOKEN)
    return sequence


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------
def song_has_required_annotations(song: dict, min_frames: int) -> bool:
    """Return True if the song has enough melody+chord data to be useful."""
    melody = song.get("annotations", {}).get("melody", [])
    harmony = song.get("annotations", {}).get("harmony", [])
    if not harmony:
        return False
    if not melody:
        return False
    frames_in_melody = sum(
        int(round((note["offset"] - note["onset"]) * FRAMES_PER_BEAT))
        for note in melody
    )
    return frames_in_melody >= min_frames


def primary_meter_from_song(song: dict) -> tuple[int, int]:
    """Extract the song's (beats_per_bar, beat_unit) from its meters annotation.

    Hooktheory stores time signatures per song in `annotations.meters`
    as a list of {beat, beats_per_bar, beat_unit} dicts — one entry per
    meter change, with `beat` = num_beats position where the change
    happens. Most songs have a single meter starting at beat 0.

    Multi-meter songs (e.g. 4/4 → 2/4 → 4/4) return the FIRST meter,
    matching the convention used elsewhere in the codebase that treats
    the first segment as the song's "primary" meter.

    Songs missing the meters field fall back to 4/4 (the dominant
    case in Hooktheory, ~90% of songs).

    Returns: (beats_per_bar, beat_unit)
    """
    meters = (song.get("annotations") or {}).get("meters") or []
    if not meters:
        return 4, 4
    first = meters[0]
    return int(first.get("beats_per_bar", 4)), int(first.get("beat_unit", 4))


__all__ = [
    "BAR_TOKEN",
    "BOS_TOKEN",
    "CHORD_TOKEN_OFFSET",
    "CHORD_VOCAB_END",
    "CHORD_VOCAB_SIZE",
    "EOS_TOKEN",
    "FRAMES_PER_BAR",
    "FRAMES_PER_BEAT",
    "MEL_REST",
    "MELODY_OCTAVE_MAX",
    "MELODY_OCTAVE_MIN",
    "MELODY_TOKEN_OFFSET",
    "MELODY_VOCAB_END",
    "PAD_TOKEN",
    "VOCAB_SIZE",
    "align_song_to_frames",
    "frames_per_bar_for_meter",
    "is_chord_token",
    "is_melody_token",
    "melody_token",
    "primary_meter_from_song",
    "song_has_required_annotations",
    "song_to_unrolled_sequence",
]