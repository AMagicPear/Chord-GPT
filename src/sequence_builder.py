"""Reference-frame-aware melody/chord sequence construction.

This module is deliberately separate from ``melody_parser``. The latter is
the frozen legacy default used by released checkpoints; this builder makes
the melody frame and chord representation explicit for controlled studies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from .chord_representations import ChordRepresentation


BOS_TOKEN = 0
EOS_TOKEN = 1
BAR_TOKEN = 2
MEL_REST = 3
MELODY_TOKEN_OFFSET = 4
MELODY_OCTAVE_MIN = -2
MELODY_OCTAVE_MAX = 2
MELODY_VOCAB_END = MELODY_TOKEN_OFFSET + 5 * 12
FRAMES_PER_BEAT = 4
FRAMES_PER_BAR = 16


class MelodyFrame(str, Enum):
    ABSOLUTE = "absolute"
    RELATIVE = "relative"


@dataclass(frozen=True)
class SequenceLayout:
    """Vocabulary and positional roles for one chord representation."""

    chord_vocab_size: int

    @property
    def chord_token_offset(self) -> int:
        return MELODY_VOCAB_END

    @property
    def chord_vocab_end(self) -> int:
        return self.chord_token_offset + self.chord_vocab_size

    @property
    def pad_token(self) -> int:
        return self.chord_vocab_end

    @property
    def vocab_size(self) -> int:
        return self.pad_token + 1

    def is_chord_token(self, token: int) -> bool:
        return self.chord_token_offset <= token < self.chord_vocab_end

    def metadata(self) -> dict[str, int]:
        return {
            "bos_token": BOS_TOKEN,
            "eos_token": EOS_TOKEN,
            "bar_token": BAR_TOKEN,
            "melody_rest_token": MEL_REST,
            "melody_token_offset": MELODY_TOKEN_OFFSET,
            "melody_vocab_end": MELODY_VOCAB_END,
            "chord_token_offset": self.chord_token_offset,
            "chord_vocab_end": self.chord_vocab_end,
            "pad_token": self.pad_token,
            "vocab_size": self.vocab_size,
        }


@dataclass(frozen=True)
class SequenceCondition:
    """One cell in the melody-frame x chord-representation experiment."""

    name: str
    melody_frame: MelodyFrame
    chord_representation: ChordRepresentation

    @property
    def layout(self) -> SequenceLayout:
        return SequenceLayout(self.chord_representation.chord_vocab_size)

    @property
    def cache_namespace(self) -> str:
        rep = self.chord_representation
        return (
            f"sequence-matrix-v2--melody-{self.melody_frame.value}"
            f"--chord-{rep.name}-{rep.version}"
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "melody_frame": self.melody_frame.value,
            "chord_representation": self.chord_representation.metadata(),
            "cache_namespace": self.cache_namespace,
            "layout": self.layout.metadata(),
        }


@dataclass(frozen=True)
class BuiltSequence:
    """A token sequence plus positional chord-role metadata.

    An uncovered chord frame uses ``MEL_REST`` for legacy compatibility, so
    consumers must use ``chord_slot_positions`` rather than infer role solely
    from token value.
    """

    condition: SequenceCondition
    tokens: list[int]
    chord_slot_positions: tuple[int, ...]

    def is_chord_slot(self, position: int) -> bool:
        return position in self.chord_slot_positions


def melody_token(octave: int, pitch_class: int) -> int:
    """Encode a frame-local pitch class into the shared 60-note melody range."""
    if not (MELODY_OCTAVE_MIN <= octave <= MELODY_OCTAVE_MAX):
        return MEL_REST
    if not (0 <= pitch_class < 12):
        return MEL_REST
    return MELODY_TOKEN_OFFSET + (octave - MELODY_OCTAVE_MIN) * 12 + pitch_class


def _beat_to_frame(beat: float, frames_per_beat: int) -> int:
    return int(beat * frames_per_beat)


def _melody_pitch_class(
    note: dict[str, Any], tonic_pitch_class: int, melody_frame: MelodyFrame
) -> int:
    absolute_pitch_class = int(note.get("pitch_class", 0)) % 12
    if melody_frame is MelodyFrame.ABSOLUTE:
        return absolute_pitch_class
    return (absolute_pitch_class - tonic_pitch_class) % 12


def build_sequence(
    condition: SequenceCondition,
    melody: list[dict[str, Any]],
    chords: list[dict[str, Any]],
    total_beats: int,
    tonic_pitch_class: int,
    *,
    frames_per_beat: int = FRAMES_PER_BEAT,
    frames_per_bar: int = FRAMES_PER_BAR,
) -> BuiltSequence:
    """Build one explicitly configured interleaved sequence.

    Every frame contributes a melody position followed by a chord position.
    ``BAR_TOKEN`` appears only between bars; therefore all four matrix cells
    get equal lengths and identical frame-to-token positions for one source
    annotation.
    """
    if frames_per_beat <= 0:
        raise ValueError("frames_per_beat must be positive")
    if frames_per_bar <= 0:
        raise ValueError("frames_per_bar must be positive")
    if not isinstance(tonic_pitch_class, int):
        raise TypeError("tonic_pitch_class must be an integer")
    tonic = tonic_pitch_class % 12
    total_frames = max(1, _beat_to_frame(total_beats, frames_per_beat))
    melody_at_frame = [MEL_REST] * total_frames
    chord_at_frame: list[int | None] = [None] * total_frames

    for note in melody:
        onset = _beat_to_frame(note["onset"], frames_per_beat)
        offset = _beat_to_frame(note["offset"], frames_per_beat)
        if offset <= onset:
            offset = onset + 1
        token = melody_token(
            int(note.get("octave", 0)),
            _melody_pitch_class(note, tonic, condition.melody_frame),
        )
        for frame in range(max(0, onset), min(total_frames, offset)):
            melody_at_frame[frame] = token

    for chord in chords:
        onset = _beat_to_frame(chord["onset"], frames_per_beat)
        offset = _beat_to_frame(chord["offset"], frames_per_beat)
        if offset <= onset:
            offset = onset + 1
        token = condition.chord_representation.encode(chord, tonic)
        for frame in range(max(0, onset), min(total_frames, offset)):
            chord_at_frame[frame] = token

    layout = condition.layout
    tokens = [BOS_TOKEN]
    chord_slots: list[int] = []
    for frame_start in range(0, total_frames, frames_per_bar):
        if frame_start:
            tokens.append(BAR_TOKEN)
        frame_end = min(frame_start + frames_per_bar, total_frames)
        for frame in range(frame_start, frame_end):
            tokens.append(melody_at_frame[frame])
            chord_slots.append(len(tokens))
            chord_id = chord_at_frame[frame]
            tokens.append(MEL_REST if chord_id is None else layout.chord_token_offset + chord_id)
    tokens.append(EOS_TOKEN)
    return BuiltSequence(condition, tokens, tuple(chord_slots))


__all__ = [
    "BAR_TOKEN",
    "BOS_TOKEN",
    "BuiltSequence",
    "EOS_TOKEN",
    "FRAMES_PER_BAR",
    "FRAMES_PER_BEAT",
    "MEL_REST",
    "MELODY_TOKEN_OFFSET",
    "MELODY_VOCAB_END",
    "MelodyFrame",
    "SequenceCondition",
    "SequenceLayout",
    "build_sequence",
    "melody_token",
]
