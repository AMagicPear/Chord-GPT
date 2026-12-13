"""Canonical music-theory chord vocabulary with exact chroma & inversion support.

Design goals:
1. Expressive coverage: 26 canonical chord qualities cover ~98.7% of all
   Hooktheory chord events with exact pitch-class-set fidelity.
2. No destructive fallback: rare chord shapes (~1.3%) map to the canonical
   quality with highest pitch-class-set similarity (respecting major/minor/dim
   3rd quality), never blindly collapsing minor/7th chords into major.
3. Exact C12 equivariance: chord_id = root_pc * NUM_QUALITIES + quality_id
   (for root_pc in 0..11), plus NO_CHORD_ID = 12 * NUM_QUALITIES.
   Shifting pitch classes by +k (mod 12) shifts root_pc and bass_pc by +k
   while leaving quality_id and NO_CHORD invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable


@dataclass(frozen=True)
class ChordQuality:
    id: int
    name: str
    symbol: str
    pcs: tuple[int, ...]        # pitch classes > 0 relative to root (sorted, in 1..11)
    intervals: tuple[int, ...]  # canonical root-position semitone offsets from root (excluding 0)
    triad: str                  # coarse triad family: maj, min, dim, aug, sus, power


# 26 canonical qualities ordered roughly by Hooktheory prevalence.
CANONICAL_QUALITIES: tuple[ChordQuality, ...] = (
    ChordQuality(0,  "maj",      "",         (4, 7),            (4, 7),             "maj"),
    ChordQuality(1,  "min",      "m",        (3, 7),            (3, 7),             "min"),
    ChordQuality(2,  "min7",     "m7",       (3, 7, 10),        (3, 7, 10),         "min"),
    ChordQuality(3,  "dom7",     "7",        (4, 7, 10),        (4, 7, 10),         "maj"),
    ChordQuality(4,  "maj7",     "maj7",     (4, 7, 11),        (4, 7, 11),         "maj"),
    ChordQuality(5,  "sus4",     "sus4",     (5, 7),            (5, 7),             "sus"),
    ChordQuality(6,  "add9",     "add9",     (2, 4, 7),         (4, 7, 14),         "maj"),
    ChordQuality(7,  "dim",      "dim",      (3, 6),            (3, 6),             "dim"),
    ChordQuality(8,  "sus2",     "sus2",     (2, 7),            (2, 7),             "sus"),
    ChordQuality(9,  "m7b5",     "m7b5",     (3, 6, 10),        (3, 6, 10),         "dim"),
    ChordQuality(10, "7sus4",    "7sus4",    (5, 7, 10),        (5, 7, 10),         "sus"),
    ChordQuality(11, "min9",     "m9",       (2, 3, 7, 10),     (3, 7, 10, 14),     "min"),
    ChordQuality(12, "madd9",    "madd9",    (2, 3, 7),         (3, 7, 14),         "min"),
    ChordQuality(13, "maj9",     "maj9",     (2, 4, 7, 11),     (4, 7, 11, 14),     "maj"),
    ChordQuality(14, "dom11",    "11",       (2, 4, 5, 7, 10),  (4, 7, 10, 14, 17), "maj"),
    ChordQuality(15, "7sus2",    "7sus2",    (2, 7, 10),        (2, 7, 10),         "sus"),
    ChordQuality(16, "min11",    "m11",      (2, 3, 5, 7, 10),  (3, 7, 10, 14, 17), "min"),
    ChordQuality(17, "maj7sus2", "maj7sus2", (2, 7, 11),        (2, 7, 11),         "sus"),
    ChordQuality(18, "dim7",     "dim7",     (3, 6, 9),         (3, 6, 9),          "dim"),
    ChordQuality(19, "dom9",     "9",        (2, 4, 7, 10),     (4, 7, 10, 14),     "maj"),
    ChordQuality(20, "sus24",    "sus24",    (2, 5, 7),         (2, 5, 7),          "sus"),
    ChordQuality(21, "power",    "5",        (7,),              (7,),               "power"),
    ChordQuality(22, "aug",      "aug",      (4, 8),            (4, 8),             "aug"),
    ChordQuality(23, "maj6",     "6",        (4, 7, 9),         (4, 7, 9),          "maj"),
    ChordQuality(24, "minmaj7",  "mMaj7",    (3, 7, 11),        (3, 7, 11),         "min"),
    ChordQuality(25, "dom7b9",   "7b9",      (1, 4, 7, 10),     (4, 7, 10, 13),     "maj"),
)

NUM_QUALITIES: int = len(CANONICAL_QUALITIES)        # 26
NUM_PITCH_CLASSES: int = 12
NUM_CHORD_CLASSES: int = NUM_PITCH_CLASSES * NUM_QUALITIES  # 312
NO_CHORD_ID: int = NUM_CHORD_CLASSES                 # 312
TOTAL_CHORD_VOCAB: int = NUM_CHORD_CLASSES + 1       # 313
NO_ROOT_ID: int = 12
NO_QUALITY_ID: int = NUM_QUALITIES
NO_BASS_ID: int = 12

# Harmonic rhythm actions
ACTION_HOLD: int = 0
ACTION_NEW_CHORD: int = 1
ACTION_NO_CHORD: int = 2
NUM_ACTIONS: int = 3

# Mode taxonomy from Hooktheory scale_degree_intervals
SCALE_TO_MODE: dict[tuple[int, ...], int] = {
    (2, 2, 1, 2, 2, 2): 0,  # Ionian / Major
    (2, 1, 2, 2, 1, 2): 1,  # Aeolian / Natural Minor
    (2, 2, 1, 2, 2, 1): 2,  # Mixolydian
    (2, 1, 2, 2, 2, 1): 3,  # Dorian
    (1, 2, 2, 2, 1, 2): 4,  # Phrygian
    (2, 2, 2, 1, 2, 2): 5,  # Lydian
}
NUM_MODES: int = 7  # 0..5 above + 6 = other
MODE_NAMES: tuple[str, ...] = (
    "major", "minor", "mixolydian", "dorian", "phrygian", "lydian", "other"
)

PC_NAMES_SHARP: tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
)
PC_NAMES_FLAT: tuple[str, ...] = (
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"
)

# Exact lookup from relative pitch-class set -> quality_id
_PCS_TO_QUALITY: dict[tuple[int, ...], int] = {
    q.pcs: q.id for q in CANONICAL_QUALITIES
}

# Precomputed chroma templates [NUM_QUALITIES, 12] (for root=0)
QUALITY_CHROMA_TEMPLATES: list[list[float]] = []
for _q in CANONICAL_QUALITIES:
    _vec = [0.0] * 12
    _vec[0] = 1.0
    for _pc in _q.pcs:
        _vec[_pc] = 1.0
    QUALITY_CHROMA_TEMPLATES.append(_vec)

# Precomputed full chord chroma matrix [TOTAL_CHORD_VOCAB, 12]
CHORD_CHROMA_MATRIX: list[list[float]] = []
for _r in range(12):
    for _q in CANONICAL_QUALITIES:
        _vec = [0.0] * 12
        _vec[_r] = 1.0
        for _pc in _q.pcs:
            _vec[(_r + _pc) % 12] = 1.0
        CHORD_CHROMA_MATRIX.append(_vec)
CHORD_CHROMA_MATRIX.append([0.0] * 12)  # NO_CHORD_ID

# Precomputed triad class IDs per quality
TRIAD_CLASS_NAMES: tuple[str, ...] = ("maj", "min", "dim", "aug", "sus", "power")
_TRIAD_NAME_TO_ID = {name: i for i, name in enumerate(TRIAD_CLASS_NAMES)}
QUALITY_TO_TRIAD_ID: tuple[int, ...] = tuple(
    _TRIAD_NAME_TO_ID[q.triad] for q in CANONICAL_QUALITIES
)


def intervals_to_pcs(root_position_intervals: Iterable[int]) -> tuple[int, ...]:
    """Convert Hooktheory gap intervals [g1, g2, ...] into sorted relative PCs in 1..11."""
    pcs: set[int] = set()
    acc = 0
    for gap in root_position_intervals:
        acc += int(gap)
        pc = acc % 12
        if pc != 0:
            pcs.add(pc)
    return tuple(sorted(pcs))


@lru_cache(maxsize=1024)
def pcs_to_quality_id(pcs: tuple[int, ...]) -> int:
    """Map any relative pitch-class set to the best canonical quality_id (0..25)."""
    if pcs in _PCS_TO_QUALITY:
        return _PCS_TO_QUALITY[pcs]
    if not pcs:
        return 21  # power / unison closest sparse chord

    target = set(pcs) | {0}
    has_maj3 = 4 in target
    has_min3 = 3 in target
    has_dim5 = (6 in target) and (7 not in target)
    has_aug5 = (8 in target) and (7 not in target)
    has_dom7 = 10 in target
    has_maj7 = 11 in target

    best_id = 0
    best_score = -1e9
    for q in CANONICAL_QUALITIES:
        cand = set(q.pcs) | {0}
        inter = len(target & cand)
        dice = 2.0 * inter / (len(target) + len(cand))
        bonus = 0.0
        # Strongly respect major/minor/dim/aug third & fifth quality
        if has_min3 and not has_maj3 and (3 in cand) and (4 not in cand):
            bonus += 0.35
        elif has_maj3 and not has_min3 and (4 in cand) and (3 not in cand):
            bonus += 0.35
        elif not has_maj3 and not has_min3 and q.triad in ("sus", "power"):
            bonus += 0.25
        if has_dim5 and (6 in cand):
            bonus += 0.20
        if has_aug5 and (8 in cand):
            bonus += 0.20
        if has_dom7 and (10 in cand):
            bonus += 0.12
        if has_maj7 and (11 in cand):
            bonus += 0.12
        # Mild frequency tie-breaker (lower id = more common)
        score = dice + bonus - 1e-4 * q.id
        if score > best_score:
            best_score = score
            best_id = q.id
    return best_id


def encode_hooktheory_chord(chord: dict) -> tuple[int, int, int, int, list[float]]:
    """Encode a Hooktheory chord dict into:
    (root_pc, quality_id, chord_id, bass_pc, exact_chroma_12).
    """
    root_pc = int(chord["root_pitch_class"]) % 12
    raw_iv = chord.get("root_position_intervals") or []
    pcs = intervals_to_pcs(raw_iv)
    qual_id = pcs_to_quality_id(pcs)
    chord_id = root_pc * NUM_QUALITIES + qual_id

    # Exact chroma from raw Hooktheory intervals (zero approximation)
    chroma = [0.0] * 12
    chroma[root_pc] = 1.0
    for pc in pcs:
        chroma[(root_pc + pc) % 12] = 1.0

    # Exact bass pitch class from inversion
    inv = int(chord.get("inversion", 0) or 0)
    notes = [0]
    for g in raw_iv:
        notes.append(notes[-1] + int(g))
    if 0 <= inv < len(notes):
        bass_pc = (root_pc + notes[inv]) % 12
    else:
        bass_pc = root_pc

    return root_pc, qual_id, chord_id, bass_pc, chroma


def encode_mode(scale_degree_intervals: Iterable[int] | None) -> int:
    if not scale_degree_intervals:
        return 6
    return SCALE_TO_MODE.get(tuple(int(x) for x in scale_degree_intervals), 6)


def decode_chord_id(chord_id: int) -> tuple[int, int]:
    """Return (root_pc, quality_id), or (NO_ROOT_ID, NO_QUALITY_ID) for N.C."""
    if chord_id == NO_CHORD_ID or chord_id < 0 or chord_id >= NUM_CHORD_CLASSES:
        return NO_ROOT_ID, NO_QUALITY_ID
    return chord_id // NUM_QUALITIES, chord_id % NUM_QUALITIES


def transpose_chord_id(chord_id: int, semitones: int) -> int:
    if chord_id == NO_CHORD_ID:
        return NO_CHORD_ID
    r, q = decode_chord_id(chord_id)
    return ((r + semitones) % 12) * NUM_QUALITIES + q


def transpose_bass_pc(bass_pc: int, semitones: int) -> int:
    if bass_pc == NO_BASS_ID:
        return NO_BASS_ID
    return (bass_pc + semitones) % 12


def chord_to_symbol(
    chord_id: int,
    bass_pc: int | None = None,
    use_flats: bool = False,
) -> str:
    """Format a chord ID + optional bass pitch class as e.g. 'G7/B' or 'Am7'."""
    if chord_id == NO_CHORD_ID:
        return "N.C."
    r, q = decode_chord_id(chord_id)
    names = PC_NAMES_FLAT if use_flats else PC_NAMES_SHARP
    sym = f"{names[r]}{CANONICAL_QUALITIES[q].symbol}"
    if bass_pc is not None and 0 <= bass_pc < 12 and bass_pc != r:
        sym = f"{sym}/{names[bass_pc]}"
    return sym


def chord_id_to_chroma(chord_id: int) -> list[float]:
    if 0 <= chord_id <= NO_CHORD_ID:
        return CHORD_CHROMA_MATRIX[chord_id]
    return [0.0] * 12


def valid_bass_mask_for_chord(chord_id: int) -> list[bool]:
    """Return a 12-bool mask of pitch classes that belong to this chord (plus root)."""
    if chord_id == NO_CHORD_ID:
        return [False] * 12
    chroma = CHORD_CHROMA_MATRIX[chord_id]
    return [c > 0.5 for c in chroma]
