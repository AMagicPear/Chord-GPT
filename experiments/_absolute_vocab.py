"""Shared vocab constants for the absolute-pitch baseline.

Extracted from 02_train_absolute_baseline.py so other scripts can
import these constants without dragging in the training loop.
"""

from __future__ import annotations

# Original (Phase 2) chord encoding: root_pitch_class * 95 + interval_code
INTERVAL_VOCAB_SIZE = 95


def _intervals_to_cumulative(intervals: list[int]) -> tuple[int, ...]:
    """Convert gaps (Hooktheory's format) to cumulative offsets."""
    offsets = []
    running = 0
    for gap in intervals:
        running += gap
        offsets.append(running)
    return tuple(offsets)


# Melody vocab (same layout as Tonnetz branch)
BOS_TOKEN = 0
EOS_TOKEN = 1
BAR_TOKEN = 2
MELODY_TOKEN_OFFSET = 4
MELODY_OCTAVE_MIN = -2
MELODY_OCTAVE_MAX = 2
MELODY_VOCAB_END = MELODY_TOKEN_OFFSET + (MELODY_OCTAVE_MAX - MELODY_OCTAVE_MIN + 1) * 12
MEL_REST = 3

# Chord vocab (absolute-pitch root * 95 + interval_code)
CHORD_TOKEN_OFFSET = MELODY_VOCAB_END
CHORD_VOCAB_SIZE = 12 * INTERVAL_VOCAB_SIZE          # 1140
CHORD_VOCAB_END = CHORD_TOKEN_OFFSET + CHORD_VOCAB_SIZE

PAD_TOKEN = CHORD_VOCAB_END
VOCAB_SIZE = PAD_TOKEN + 1

FRAMES_PER_BEAT = 4
FRAMES_PER_BAR = 16


def melody_token_absolute(octave: int, pitch_class: int) -> int:
    """Encode (octave_offset, ABSOLUTE pitch_class) as a melody token."""
    if not (MELODY_OCTAVE_MIN <= octave <= MELODY_OCTAVE_MAX):
        return MEL_REST
    if not (0 <= pitch_class < 12):
        return MEL_REST
    return MELODY_TOKEN_OFFSET + (octave - MELODY_OCTAVE_MIN) * 12 + pitch_class


def encode_chord_absolute(raw_chord: dict) -> int | None:
    """Encode a Hooktheory chord dict to an absolute-pitch chord token."""
    raw_interval = raw_chord.get("root_position_intervals", [])
    sig = _intervals_to_cumulative(raw_interval)
    if not sig:
        interval_code = 0
    else:
        h = 0
        for i, x in enumerate(sig):
            h = (h * 31 + x * (i + 1)) % 95
        interval_code = (h % 94) + 1
    root_pitch = raw_chord["root_pitch_class"] % 12
    return root_pitch * INTERVAL_VOCAB_SIZE + interval_code


def song_to_unrolled_sequence_absolute(
    melody: list[dict],
    chords: list[dict],
    total_beats: int,
) -> list[int]:
    """Build the absolute-pitch sequence used by the baseline model."""
    total_frames = max(1, int(total_beats * FRAMES_PER_BEAT))
    melody_at_frame = [MEL_REST] * total_frames
    for note in melody:
        token = melody_token_absolute(
            note.get("octave", 0), note.get("pitch_class", 0)
        )
        onset = int(note["onset"] * FRAMES_PER_BEAT)
        offset = max(onset + 1, int(note["offset"] * FRAMES_PER_BEAT))
        for frame in range(max(0, onset), min(total_frames, offset)):
            melody_at_frame[frame] = token

    chord_at_frame: list[int | None] = [None] * total_frames
    for chord in chords:
        token = encode_chord_absolute(chord)
        onset = int(chord["onset"] * FRAMES_PER_BEAT)
        offset = max(onset + 1, int(chord["offset"] * FRAMES_PER_BEAT))
        for frame in range(max(0, onset), min(total_frames, offset)):
            chord_at_frame[frame] = token

    sequence = [BOS_TOKEN]
    for frame_start in range(0, total_frames, FRAMES_PER_BAR):
        if frame_start:
            sequence.append(BAR_TOKEN)
        frame_end = min(frame_start + FRAMES_PER_BAR, total_frames)
        for melody_token, chord_token in zip(
            melody_at_frame[frame_start:frame_end],
            chord_at_frame[frame_start:frame_end],
        ):
            sequence.append(melody_token)
            sequence.append(
                MEL_REST if chord_token is None else chord_token + CHORD_TOKEN_OFFSET
            )
    sequence.append(EOS_TOKEN)
    return sequence
