"""Chord vocabulary for Chord-GPT (Tonnetz version).

Each chord is encoded as a single integer in [0, CHORD_VOCAB_SIZE) where
CHORD_VOCAB_SIZE = NUM_FIFTHS * NUM_THIRDS * NUM_QUALITIES = 13 * 5 * 16 = 1040.

The encoding is: token = F_idx * (NUM_C * NUM_Q) + C_idx * NUM_Q + Q

where (F, C, Q) is the chord's Tonnetz coordinates relative to the song's
tonic. See `tonnetz.py` for the coordinate math.

We use musicpy to:
- Reconstruct a musicpy.chord object from the relative root + quality
- Build the actual MIDI note pitches at decode time (in absolute space)

The `_gaps_to_root_offsets` and `_CHORD_TYPE_BY_OFFSETS` machinery from
the original chord_vocab.py is preserved so we can still classify
Hooktheory chord shapes into quality buckets.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import musicpy

from .tonnetz import (
    CHORD_VOCAB_SIZE,
    ID_TO_QUALITY_NAME,
    NUM_FIFTHS,
    NUM_QUALITIES,
    NUM_THIRDS,
    QUALITY_NAME_TO_ID,
    TONNETZ_FIFTHS_MAX,
    TONNETZ_FIFTHS_MIN,
    TONNETZ_THIRDS_MAX,
    TONNETZ_THIRDS_MIN,
    bucket_quality,
    relative_to_tonnetz,
    tonnetz_token,
    tonnetz_untoken,
)


# ---------------------------------------------------------------------------
# Musicpy chord reconstruction (kept from original chord_vocab.py)
# ---------------------------------------------------------------------------
def make_chord(raw_chord: dict) -> musicpy.chord:
    """Reconstruct a musicpy.chord from a Hooktheory chord dict.

    The Hooktheory data uses root_pitch_class in absolute MIDI pitch class
    space (0-11). For Tonnetz encoding, the caller is expected to first
    convert this to relative pitch (subtract the song's tonic). This
    function handles only the absolute reconstruction; pass already-relative
    roots when working in Tonnetz space.
    """
    base_note = musicpy.N("C5").up(raw_chord["root_pitch_class"])
    raw_interval = raw_chord["root_position_intervals"]
    notes = [base_note] + [
        base_note.up(sum(raw_interval[: i + 1])) for i in range(len(raw_interval))
    ]
    return musicpy.chord(notes)


# ---------------------------------------------------------------------------
# Hooktheory chord dict → (relative_root, interval_signature, quality_id)
# ---------------------------------------------------------------------------
def _intervals_to_root_offsets(intervals: list[int]) -> tuple[int, ...]:
    """Hooktheory stores `root_position_intervals` as gaps between
    consecutive chord notes (not as cumulative offsets). For example:

        [4, 3]    → root + 4 + (4+3) = root + 4 + 7 = major triad
        [3, 4]    → root + 3 + (3+4) = root + 3 + 7 = minor triad
        [4, 3, 3] → root + 4 + 7 + 10 = dominant 7th
        [3, 6]    → root + 3 + (3+6) = root + 3 + 9  = ?

    We accumulate the gaps into cumulative semitone offsets from the
    chord root, so the result matches musicpy's chordTypes values
    (which are cumulative). The cumulative signature is then used to
    look up the chord quality in `_SIGNATURE_TO_QUALITY` in tonnetz.py.
    """
    offsets = []
    running = 0
    for gap in intervals:
        running += gap
        offsets.append(running)
    return tuple(offsets)


def chord_to_quality(
    raw_chord: dict,
    tonic_pitch_class: int,
) -> tuple[int, tuple[int, ...], int]:
    """Convert a Hooktheory chord dict to (relative_root, signature, quality_id).

    raw_chord: Hooktheory chord dict (absolute root_pitch_class, etc.)
    tonic_pitch_class: song's tonic (0-11). Used to compute relative_root.

    Returns (relative_root, interval_signature, quality_id):
      - relative_root: (raw_root - tonic) mod 12, in [0, 12)
      - interval_signature: cumulative semitone offsets from root
      - quality_id: Tonnetz quality bucket (0-15)
    """
    absolute_root = raw_chord["root_pitch_class"] % 12
    relative_root = (absolute_root - tonic_pitch_class) % 12
    signature = _intervals_to_root_offsets(raw_chord["root_position_intervals"])
    quality_id = bucket_quality(signature)
    return (relative_root, signature, quality_id)


# ---------------------------------------------------------------------------
# Encoding: Hooktheory chord + tonic → Tonnetz token
# ---------------------------------------------------------------------------
def encode_chord(
    raw_chord: dict,
    tonic_pitch_class: int,
) -> Optional[int]:
    """Encode a Hooktheory chord dict + tonic into a single Tonnetz token.

    Returns the integer token in [0, CHORD_VOCAB_SIZE), or None if the
    chord shape is unrecognised AND not even classifiable into "other".
    (In practice this never returns None — every chord maps to *some*
    bucket.)
    """
    relative_root, _, quality_id = chord_to_quality(raw_chord, tonic_pitch_class)
    F, C, Q = relative_to_tonnetz(relative_root, quality_id)
    return tonnetz_token(F, C, Q)


# ---------------------------------------------------------------------------
# Decoding: Tonnetz token → (relative_root, quality_id, musicpy.chord)
# ---------------------------------------------------------------------------
def _canonical_chord_for_quality(quality_id: int) -> musicpy.chord:
    """Build a canonical musicpy chord rooted at C with the given quality."""
    name = ID_TO_QUALITY_NAME[quality_id]
    # Default shape: C major triad. Other shapes are constructed by
    # adding the right intervals.
    if name == "major":
        return musicpy.get_chord("C", "major")
    if name == "minor":
        return musicpy.get_chord("C", "minor")
    if name == "dom7":
        return musicpy.get_chord("C", "dom7")
    if name == "maj7":
        return musicpy.get_chord("C", "maj7")
    if name == "min7":
        return musicpy.get_chord("C", "min7")
    if name == "dim":
        return musicpy.get_chord("C", "dim")
    if name == "dim7":
        return musicpy.get_chord("C", "dim7")
    if name == "aug":
        return musicpy.get_chord("C", "aug")
    if name == "sus2":
        return musicpy.chord([musicpy.N("C"), musicpy.N("D"), musicpy.N("G")])
    if name == "sus4":
        return musicpy.chord([musicpy.N("C"), musicpy.N("F"), musicpy.N("G")])
    if name == "m7b5":
        return musicpy.get_chord("C", "m7b5")
    if name == "maj9":
        return musicpy.get_chord("C", "maj9")
    if name == "min9":
        # musicpy has no "min9" alias; build C-Eb-G-Bb-D manually
        return musicpy.chord([
            musicpy.N("C"), musicpy.N("Eb"), musicpy.N("G"),
            musicpy.N("Bb"), musicpy.N("D"),
        ])
    if name == "dom9":
        return musicpy.get_chord("C", "9")
    if name == "add9":
        return musicpy.chord([musicpy.N("C"), musicpy.N("E"), musicpy.N("G"), musicpy.N("D")])
    # "other" — fall back to a major triad
    return musicpy.get_chord("C", "major")


def decode_chord(
    token: int,
    scale_pitch: int = 0,
) -> tuple[int, int, musicpy.chord]:
    """Decode a Tonnetz token into (relative_root, quality_id, musicpy.chord).

    scale_pitch: optional tonic offset in semitones. The reconstructed
    chord is lifted by `relative_root + scale_pitch` semitones from C5,
    giving the absolute MIDI pitch for the chord root.

    Returns (relative_root, quality_id, chord_object):
      - relative_root: pitch class offset from song tonic, [0, 12)
      - quality_id: Tonnetz quality bucket
      - chord_object: musicpy.chord with notes at the correct absolute pitches
    """
    if not (0 <= token < CHORD_VOCAB_SIZE):
        raise ValueError(f"chord token {token} out of range [0, {CHORD_VOCAB_SIZE})")

    F, C, Q = tonnetz_untoken(token)
    # Reconstruct relative_root from F (F * 7 mod 12 = root_pitch_class
    # when the Tonnetz position is at the chord's own fifth).
    relative_root = (F * 7) % 12
    chord_root_midi = (relative_root + scale_pitch) % 12
    ch = _canonical_chord_for_quality(Q)
    ch = ch.up(chord_root_midi)
    return (relative_root, Q, ch)


# ---------------------------------------------------------------------------
# Convenience: pretty-print a Tonnetz token
# ---------------------------------------------------------------------------
def chord_label(token: int, scale_pitch: int = 0, use_flats: bool = False,
                absolute: bool = True) -> str:
    """Pretty-print a chord token as e.g. 'C major' or 'F# minor'.

    absolute=True (default): the label shows the ABSOLUTE root pitch class
        (relative_root + scale_pitch), which is what the MIDI will actually
        sound.
    absolute=False: the label shows the relative root (offset from tonic).
        Useful for showing the underlying Tonnetz position.
    """
    from .key_detector import PC_NAMES, PC_NAMES_FLAT
    names = PC_NAMES_FLAT if use_flats else PC_NAMES
    relative_root, Q, _ = decode_chord(token, scale_pitch=scale_pitch)
    if absolute:
        display_root = (relative_root + scale_pitch) % 12
    else:
        display_root = relative_root
    return f"{names[display_root]} {ID_TO_QUALITY_NAME[Q]}"


__all__ = [
    "CHORD_VOCAB_SIZE",
    "chord_label",
    "chord_to_quality",
    "decode_chord",
    "encode_chord",
    "make_chord",
]