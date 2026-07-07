"""Krumhansl-Schmuckler key detection from a melody's pitch distribution.

Given a melody (sequence of MIDI pitches or pitch classes, optionally
weighted by duration), estimate the most likely key (major or minor) and
tonic.

The algorithm:
1. Build a duration-weighted pitch-class histogram (12-dim vector).
2. For each of the 24 candidate keys (12 major + 12 minor), rotate
   the canonical Krumhansl-Schmuckler profile so it starts at the
   candidate tonic, then compute Pearson correlation with the melody's
   pitch-class distribution.
3. The candidate with the highest correlation is the detected key.

This is the standard algorithm used in MIR for key estimation. It's
not state-of-the-art (modern neural approaches do better) but it's
fast, deterministic, and good enough for our purposes.
"""

from __future__ import annotations

from typing import Optional


# Canonical Krumhansl-Schmuckler profiles.
# Each profile gives the "ideal" relative frequency of the 12 pitch
# classes in a key whose tonic is at index 0 (C in the original
# formulation). These come from Krumhansl & Schmuckler (1986),
# "Analyzing tonal music: such as the 'final' of a piece or the
# 'tonic' of a key has a higher averaged pitch prominence than the
# other pitches of the scale".
KS_MAJOR_PROFILE: tuple[float, ...] = (
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88
)
KS_MINOR_PROFILE: tuple[float, ...] = (
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17
)

PC_NAMES: tuple[str, ...] = (
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"
)
PC_NAMES_FLAT: tuple[str, ...] = (
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"
)


def _pearson(x: list[float], y: list[float]) -> float:
    """Pearson correlation coefficient between two 12-element vectors.

    Returns -1..+1. Identical patterns → 1; opposite patterns → -1.
    """
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    dx2 = sum((xi - mx) ** 2 for xi in x)
    dy2 = sum((yi - my) ** 2 for yi in y)
    if dx2 <= 0 or dy2 <= 0:
        return 0.0
    return num / (dx2 * dy2) ** 0.5


def _normalise(v: list[float]) -> list[float]:
    """Mean-centre a 12-element vector (subtractive normalisation).

    We don't divide by the L2 norm because Pearson correlation is
    already scale-invariant. Subtracting the mean removes the constant
    offset, leaving only the relative pattern.
    """
    m = sum(v) / len(v)
    return [vi - m for vi in v]


def build_pitch_class_histogram(
    pitches: list[int],
    durations: Optional[list[float]] = None,
) -> list[float]:
    """Build a duration-weighted pitch-class histogram.

    pitches: list of MIDI pitches (any octave). Negative values are
    treated as rests and skipped.
    durations: optional list of durations in beats (one per pitch).
    If None, each pitch contributes equally.

    Returns a 12-element list of cumulative durations per pitch class.
    """
    if durations is None:
        durations = [1.0] * len(pitches)
    if len(durations) != len(pitches):
        raise ValueError(
            f"pitches ({len(pitches)}) and durations ({len(durations)}) "
            "must have the same length"
        )

    hist = [0.0] * 12
    for pitch, dur in zip(pitches, durations):
        if pitch < 0:
            continue                       # rest
        hist[pitch % 12] += dur
    return hist


def detect_key(
    pitches: list[int],
    durations: Optional[list[float]] = None,
    prefer: str = "any",
) -> tuple[int, str, float]:
    """Detect the most likely key from a melody.

    Returns: (tonic_pitch_class, mode, correlation)

      - tonic_pitch_class: 0-11 (where 0 = C, 7 = G, etc.)
      - mode: 'major' or 'minor'
      - correlation: Pearson r with the best-matching profile, in [-1, +1]

    The `prefer` argument biases the search:
      - 'any': pick the highest-correlated key across all 24 candidates
      - 'major': only consider major keys
      - 'minor': only consider minor keys
    """
    if prefer not in ("any", "major", "minor"):
        raise ValueError(f"prefer must be any|major|minor, got {prefer!r}")

    hist = build_pitch_class_histogram(pitches, durations)
    if sum(hist) <= 0:
        # Empty melody — fall back to C major with correlation 0
        return (0, "major", 0.0)

    hist_n = _normalise(hist)

    best = (-2.0, 0, "major")               # (corr, tonic, mode)
    for tonic in range(12):
        # Rotate profile so its peak (the canonical tonic value 6.35)
        # lands at index `tonic`. Mathematically: rotated[i] = profile[(i - tonic) % 12].
        # In Python: rotated = profile[-tonic:] + profile[:-tonic] (left-rotate by tonic).
        for mode, profile in (
            ("major", KS_MAJOR_PROFILE),
            ("minor", KS_MINOR_PROFILE),
        ):
            if prefer == "major" and mode != "major":
                continue
            if prefer == "minor" and mode != "minor":
                continue
            profile_list = list(profile)
            rotated = list(profile_list[-tonic:]) + list(profile_list[:-tonic])
            rotated_n = _normalise(rotated)
            corr = _pearson(hist_n, rotated_n)
            if corr > best[0]:
                best = (corr, tonic, mode)

    return (best[1], best[2], best[0])


def key_to_str(tonic: int, mode: str, use_flats: bool = False) -> str:
    """Pretty-print a key as e.g. 'C major' or 'Bb minor'."""
    names = PC_NAMES_FLAT if use_flats else PC_NAMES
    return f"{names[tonic]} {mode}"


def note_name_to_pitch_class(name: str) -> int:
    """Parse a note name like 'C', 'C#', 'Db', 'eb' to its pitch class (0-11).

    Accepts both the sharp-spelled names from PC_NAMES (C, C#, D, Eb,
    E, F, F#, G, Ab, A, Bb, B) and the flat-spelled names from
    PC_NAMES_FLAT (C, Db, D, Eb, E, F, Gb, G, Ab, A, Bb, B).
    Case-insensitive. The two tables overlap on enharmonic pairs (e.g.
    both spell Eb and Bb), so the union covers all 12 pitch classes.
    """
    s = (name or "").strip()
    if not s:
        raise ValueError("note name is empty")
    upper = s.upper()
    name_to_pc: dict[str, int] = {}
    for pc, n in enumerate(PC_NAMES):
        name_to_pc.setdefault(n.upper(), pc)
    for pc, n in enumerate(PC_NAMES_FLAT):
        name_to_pc.setdefault(n.upper(), pc)
    if upper not in name_to_pc:
        valid = sorted(name_to_pc.keys())
        raise ValueError(
            f"unknown note name {name!r}; expected one of {valid}"
        )
    return name_to_pc[upper]


__all__ = [
    "KS_MAJOR_PROFILE",
    "KS_MINOR_PROFILE",
    "PC_NAMES",
    "PC_NAMES_FLAT",
    "build_pitch_class_histogram",
    "detect_key",
    "key_to_str",
    "note_name_to_pitch_class",
]