"""Parse Hooktheory melody + harmony into aligned (melody, chord) frame pairs.

Frame rate: one frame per 16th note in 4/4 time (16 frames per bar, 4
frames per beat). At each frame the parser emits a melody token and a
chord token — these pair up into the unified single-sequence vocabulary
the model will train on.

Both vocabularies (melody and chord) are *relative* — Hooktheory annotates
pitches as `pitch_class` (offset from tonic, 0-11) and `octave` (offset
from tonic octave). The chord vocabulary uses `root_pitch_class` likewise.
We stay in relative pitch throughout training; converting to absolute
MIDI is a post-step at MIDI render time.

Constants here are referenced by `chord_vocab.py` (next-up) and by
`dataset.py` (which builds the per-song aligned token sequences).
"""

from __future__ import annotations

from typing import Optional

from .chord_vocab import encode_chord

# ---------------------------------------------------------------------------
# Vocab layout (used by chord_vocab, dataset, model)
# ---------------------------------------------------------------------------
# Indices 0..2   : special tokens
# Indices 3..130 : melody tokens (1 MEL_REST + 60 (octave, pitch_class) + 67 reserved)
# Indices 131..1270 : chord tokens (existing 1140 shifted up by 131)
# Index 1271     : PAD (reserved; not normally used at training time)

BOS_TOKEN: int = 0
EOS_TOKEN: int = 1
BAR_TOKEN: int = 2

MEL_REST: int = 3                       # rest at this 16th-note frame
MELODY_TOKEN_OFFSET: int = 4             # first (octave, pc) melody token
MELODY_OCTAVE_MIN: int = -2
MELODY_OCTAVE_MAX: int = 2
MELODY_TOKEN_COUNT: int = 128            # 1 (REST) + 60 (oct*pc) + 67 reserved
MELODY_VOCAB_END: int = MELODY_TOKEN_OFFSET + (MELODY_OCTAVE_MAX - MELODY_OCTAVE_MIN + 1) * 12

CHORD_TOKEN_OFFSET: int = 131           # existing 1140 chord tokens
CHORD_VOCAB_SIZE: int = 1140

VOCAB_SIZE: int = 1272                   # = 3 special + 128 melody + 1140 chord + 1 PAD
PAD_TOKEN: int = 1271


def melody_token(octave: int, pitch_class: int) -> int:
    """Encode a (octave, pitch_class) pair as a melody token id.

    Out-of-range octaves collapse to MEL_REST — a small error in extreme
    cases that's acceptable given ≤0.1% of melody notes land outside
    [-2, +2] (see docs/data-probe.md §4).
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
    return CHORD_TOKEN_OFFSET <= token < CHORD_TOKEN_OFFSET + CHORD_VOCAB_SIZE


# ---------------------------------------------------------------------------
# Grid constants
# ---------------------------------------------------------------------------
FRAMES_PER_BEAT: int = 4                # 16th notes in 4/4
FRAMES_PER_BAR: int = 16                # 4 beats * 4


def _beat_to_frame(beat: float, frames_per_beat: int) -> int:
    """Convert a beat position to a frame index, rounding to nearest."""
    return int(round(beat * frames_per_beat))


# ---------------------------------------------------------------------------
# Frame-level sequence builder
# ---------------------------------------------------------------------------
def align_song_to_frames(
    melody: list[dict],
    chords: list[dict],
    total_beats: int,
    frames_per_beat: int = FRAMES_PER_BEAT,
) -> list[tuple[int, Optional[int]]]:
    """Build the per-frame aligned sequence for one song.

    Each output entry is `(melody_token, chord_token)` for one 16th-note
    frame. `chord_token` is `None` for frames that no chord covers (rare
    — e.g. the bar before the very first chord) so callers can decide
    whether to drop or backfill such frames.

    Melody note handling: if a note's `onset`/`offset` overlap a frame,
    the frame takes that note's token. We don't support overlapping notes
    in the same voice (Hooktheory is monophonic per the leading melody);
    later notes overwrite earlier ones on overlap.

    Chord handling: `onset`/`offset` are in beats. A chord whose beat
    range covers a frame emits that chord's token (1140-class) at every
    frame within the range. The model learns to predict the same chord
    for the whole range; this is simple, lets the model exploit
    same-bar repetition, and matches the way MIDI quantisation works.
    """
    if frames_per_beat <= 0:
        raise ValueError("frames_per_beat must be positive")
    total_frames = max(1, _beat_to_frame(total_beats, frames_per_beat))

    # 1) Melody: at each frame, find the most recent active note.
    melody_at_frame = [MEL_REST] * total_frames
    for note in melody:
        onset_frame = _beat_to_frame(note["onset"], frames_per_beat)
        offset_frame = _beat_to_frame(note["offset"], frames_per_beat)
        if offset_frame <= onset_frame:
            offset_frame = onset_frame + 1   # zero-duration safety
        token = melody_token(
            note.get("octave", 0),
            note.get("pitch_class", 0),
        )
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
        token = encode_chord(chord)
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

    Within each bar, the frames are emitted as paired (melody, chord)
    tokens: melody first, then chord for that frame. The model learns
    that positions with even index within a bar are melody (observed),
    odd positions are chord (to predict).

    ``frames_per_bar`` defaults to 16 (4/4 at the 16th-note grid). For
    other time signatures pass e.g. ``frames_per_bar=12`` for 3/4 (12
    16ths) or 6/8 (also 12 16ths at this grid).
    """
    if frames_per_bar <= 0:
        raise ValueError("frames_per_bar must be positive")
    aligned = align_song_to_frames(
        melody, chords, total_beats, frames_per_beat=frames_per_beat
    )
    sequence: list[int] = [BOS_TOKEN]

    frame_idx = 0
    total_frames = len(aligned)
    while frame_idx < total_frames:
        end = min(frame_idx + frames_per_bar, total_frames)
        for mel, chord in aligned[frame_idx:end]:
            sequence.append(mel)
            if chord is None:
                sequence.append(MEL_REST)   # no-chord fallback so we
                                            # never skip a frame; the
                                            # MEL_REST in the chord slot is
                                            # nonsense but the model
                                            # learns that it's never
                                            # sampled there.
            else:
                sequence.append(chord + CHORD_TOKEN_OFFSET)
        frame_idx = end
        if frame_idx < total_frames:
            sequence.append(BAR_TOKEN)
    sequence.append(EOS_TOKEN)
    return sequence


def frames_per_bar_for_meter(beats_per_bar: int, beat_unit: int = 4) -> int:
    """Convert a (beats, beat_unit) tuple to frames per bar at 16th-note grid.

    4/4 -> 16, 3/4 -> 12, 2/4 -> 8, 6/8 -> 12 (six 8ths), 6/4 -> 24.

    Formula: frames_per_bar = beats_per_bar * (16 // beat_unit).
    """
    sixteenths_per_beat_unit = 16 // beat_unit
    return beats_per_bar * sixteenths_per_beat_unit


def song_has_required_annotations(
    melody: list[dict] | None,
    chords: list[dict] | None,
    min_frames: int = FRAMES_PER_BAR,
) -> bool:
    """Whether `song_to_unrolled_sequence` would emit a usable sequence."""
    if not melody or not chords:
        return False
    if len(melody) < min_frames / FRAMES_PER_BEAT:    # at least ~1 bar of melody
        return False
    if len(chords) < 1:
        return False
    return True