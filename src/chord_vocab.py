"""Chord vocabulary: encode/decode chord tokens for the Hooktheory dataset.

Each chord in the Hooktheory sheetsage corpus is a dict with fields:
    onset, offset, root_pitch_class, root_position_intervals, inversion

We collapse each chord to a single integer in [0, VOCAB_SIZE), and back.
"""

from __future__ import annotations

import musicpy
from musicpy.algorithms import detect as detect_chord
from musicpy.database import NAME_OF_INTERVAL, chordTypes

# ---------------------------------------------------------------------------
# Vocabulary layout
# ---------------------------------------------------------------------------
# We split the vocabulary into three "blocks" stacked on top of each other,
# each shifted by the previous block's size:
#
#   [0, NUM_INTERVALS)                          single notes / dyads / dyad intervals
#   [NUM_INTERVALS, NUM_INTERVALS + NUM_CHORD_TYPES)   named chord types (maj7, m7, dim7, ...)
#   [NUM_INTERVALS + NUM_CHORD_TYPES, INTERVAL_VOCAB_SIZE)   polychords (hand-listed)
#
# All three are then offset by root_pitch_class * INTERVAL_VOCAB_SIZE.

NUM_INTERVALS: int = len(NAME_OF_INTERVAL)            # 22 in stock musicpy
NUM_CHORD_TYPES: int = len(list(chordTypes.keys()))    # 61 in stock musicpy

# Polyphonic chord shapes observed in the Hooktheory data. The key is the
# tuple of consecutive semitone intervals from the root; the value is the
# stable code we assign. Add more entries here as the dataset reveals new
# shapes; encode_chord_interval() will raise a clear error on unknown ones.
_POLYCHORDS_DICT: dict[tuple[int, ...], int] = {
    (1, 4, 1, 4, 11): 0,
    (2, 3, 2, 4, 9): 1,
    (3, 3, 1, 4, 10): 2,
    (3, 4, 7, 4): 3,
    (3, 3, 3, 8): 4,
    (2, 3, 2, 4, 7): 5,
    (5, 1, 8): 6,
    (4, 3, 4, 4, 5): 7,
    (4, 3, 8, 3): 8,
    (4, 4, 3, 2, 6, 2): 9,
    (4, 3, 6, 4): 10,
    (4, 3, 3, 8, 2): 11,
}
NUM_POLYCHORDS: int = len(_POLYCHORDS_DICT)            # 12

INTERVAL_VOCAB_SIZE: int = NUM_INTERVALS + NUM_CHORD_TYPES + NUM_POLYCHORDS  # 95
NUM_ROOTS: int = 12                                      # 12 pitch classes
VOCAB_SIZE: int = INTERVAL_VOCAB_SIZE * NUM_ROOTS       # 1140

PAD_TOKEN: int = VOCAB_SIZE                              # 1140, reserved

# ---------------------------------------------------------------------------
# Polyphord lookup (and reverse)
# ---------------------------------------------------------------------------
_POLYCHORDS_REVERSE: dict[int, tuple[int, ...]] = {v: k for k, v in _POLYCHORDS_DICT.items()}

# ---------------------------------------------------------------------------
# Chord-type index <-> name
# ---------------------------------------------------------------------------
# chordTypes maps a tuple of name aliases (e.g. ('major', 'M', 'maj')) to a
# tuple of musicpy intervals measured *from the root*. We assign a stable
# index to every alias tuple so that decoding is lossless within a single
# musicpy version, and we build a parallel lookup keyed by the cumulative
# semitone offset from the root (e.g. major -> (4, 7), 7 -> (4, 7, 10)).
_CHORD_TYPE_INDEX: dict[tuple, int] = {}
for _idx, _alias_tuple in enumerate(chordTypes.keys()):
    _CHORD_TYPE_INDEX[_alias_tuple] = _idx

_CHORD_TYPE_REVERSE: dict[int, tuple] = {v: k for k, v in _CHORD_TYPE_INDEX.items()}


def _semitones_from_root(chord: musicpy.chord) -> tuple[int, ...]:
    """Cumulative semitone offsets above the chord's lowest note, excluding the root itself.

    Matches the way chordTypes' values are interpreted: (M3, P5) for major
    becomes (4, 7), (M3, P5, m7) for dominant 7 becomes (4, 7, 10), and so on.
    """
    degrees = [n.degree for n in chord.notes]
    root = degrees[0]
    return tuple(d - root for d in degrees[1:])


def _gaps_between_notes(chord: musicpy.chord) -> tuple[int, ...]:
    """Semitone gaps between adjacent chord notes.

    This is the same shape as Hooktheory's `root_position_intervals` field:
    a list of consecutive intervals up from the root.
    """
    degrees = [n.degree for n in chord.notes]
    return tuple(b - a for a, b in zip(degrees, degrees[1:]))


# Build the root-offset signature -> index lookup once at import time.
# chordTypes values are root-relative intervals (M3=4, P5=7, m7=10) — we use
# iv.value (semitone count) as the signature. We also build the reverse
# lookup from gaps (Hooktheory's format) to root-offset signature.
_CHORD_TYPE_BY_OFFSETS: dict[tuple[int, ...], int] = {}
for _alias_tuple, _intervals in chordTypes.items():
    signature = tuple(_iv.value for _iv in _intervals)
    _CHORD_TYPE_BY_OFFSETS[signature] = _CHORD_TYPE_INDEX[_alias_tuple]


def _gaps_to_root_offsets(gaps) -> tuple[int, ...]:
    """Convert Hooktheory's gap list into cumulative root-relative offsets.

    Example: [4, 3] (C major) -> (4, 7); [4, 3, 3] (C7) -> (4, 7, 10).
    """
    cum: list[int] = []
    pos = 0
    for g in gaps:
        pos += g
        cum.append(pos)
    return tuple(cum)


def chord_type_name(interval_code: int) -> str | None:
    """Return a human-readable name for a chord-type code, or None."""
    if interval_code < NUM_INTERVALS:
        return None  # dyad / single note
    offset = interval_code - NUM_INTERVALS
    if offset < NUM_CHORD_TYPES:
        alias_tuple = _CHORD_TYPE_REVERSE[offset]
        return alias_tuple[0]  # canonical (first) name
    return None  # polychord


# ---------------------------------------------------------------------------
# Raw chord -> musicpy chord reconstruction
# ---------------------------------------------------------------------------
def make_chord(raw_chord: dict) -> musicpy.chord:
    """Reconstruct a musicpy.chord from a Hooktheory annotation dict.

    The Hooktheory data uses relative pitch intervals within a key, so we use
    C as the synthetic root — decoding applies the real root offset later.
    """
    base_note = musicpy.N("C5").up(raw_chord["root_pitch_class"])
    raw_interval = raw_chord["root_position_intervals"]
    notes = [base_note] + [
        base_note.up(sum(raw_interval[: i + 1])) for i in range(len(raw_interval))
    ]
    return musicpy.chord(notes)


# ---------------------------------------------------------------------------
# Encoding: chord dict -> token id
# ---------------------------------------------------------------------------
def encode_chord_interval(raw_chord: dict) -> int | None:
    """Reduce a chord's intervals to a code in [0, INTERVAL_VOCAB_SIZE).

    Returns None if the chord shape is unrecognised (caller should drop it).
    """
    raw_interval = raw_chord["root_position_intervals"]
    # single note -> use code 0 (perfect unison)
    if len(raw_interval) == 0:
        return 0
    # dyad -> encode the single interval
    if len(raw_interval) == 1:
        detected = detect_chord(make_chord(raw_chord), get_chord_type=True)
        interval_name = detected.interval_name
        if interval_name is None:
            return None
        return NAME_OF_INTERVAL[interval_name]
    # 3+ notes -> use musicpy's chord-type detector
    detected = detect_chord(make_chord(raw_chord), get_chord_type=True)
    if detected.chord_type is not None:
        canonical = musicpy.get_chord("C", detected.chord_type)
        signature = _gaps_to_root_offsets(_gaps_between_notes(canonical))
        idx = _CHORD_TYPE_BY_OFFSETS.get(signature)
        if idx is None:
            # Musicpy reported a name but its gap shape isn't in chordTypes.
            return None
        return NUM_INTERVALS + idx
    if detected.polychords is not None:
        key = tuple(raw_interval)
        if key not in _POLYCHORDS_DICT:
            return None
        return NUM_INTERVALS + NUM_CHORD_TYPES + _POLYCHORDS_DICT[key]
    return None


def encode_chord(raw_chord: dict) -> int | None:
    """Encode a Hooktheory chord dict to a single token in [0, VOCAB_SIZE)."""
    interval_code = encode_chord_interval(raw_chord)
    if interval_code is None:
        return None
    root_pitch = raw_chord["root_pitch_class"]
    return root_pitch * INTERVAL_VOCAB_SIZE + interval_code


# ---------------------------------------------------------------------------
# Decoding: token id -> (root_pitch_class, interval_code) -> musicpy.chord
# ---------------------------------------------------------------------------
def decode_chord(
    token: int, scale_pitch: int = 0
) -> tuple[int, musicpy.chord]:
    """Decode a token back into (root_pitch_class, musicpy.chord).

    scale_pitch lets you transpose by a tonic (Hooktheory uses relative keys).
    """
    if token == PAD_TOKEN:
        raise ValueError("cannot decode PAD token")
    root_pitch = token // INTERVAL_VOCAB_SIZE
    interval_code = token % INTERVAL_VOCAB_SIZE
    if interval_code < NUM_INTERVALS:
        if interval_code == 0:
            chord = musicpy.chord([musicpy.N("C")])
        else:
            chord = musicpy.get_chord_by_interval("C", [interval_code])
    elif interval_code < NUM_INTERVALS + NUM_CHORD_TYPES:
        alias_tuple = _CHORD_TYPE_REVERSE[interval_code - NUM_INTERVALS]
        chord = musicpy.get_chord("C", alias_tuple[0])
    else:
        poly_idx = interval_code - NUM_INTERVALS - NUM_CHORD_TYPES
        poly_intervals = list(_POLYCHORDS_REVERSE[poly_idx])
        chord = musicpy.get_chord_by_interval("C", poly_intervals)
    return root_pitch, chord.up(root_pitch + scale_pitch)