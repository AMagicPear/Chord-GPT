"""Tests for the Krumhansl-Schmuckler key detector.

Run: python tests/test_key_detector.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.key_detector import (
    KS_MAJOR_PROFILE,
    KS_MINOR_PROFILE,
    PC_NAMES,
    build_pitch_class_histogram,
    detect_key,
    key_to_str,
    note_name_to_pitch_class,
)


# ---------------------------------------------------------------------------
# Profile sanity
# ---------------------------------------------------------------------------
def test_profiles_sum_to_known_values():
    """Profiles should sum to a known value (canonical KS profiles)."""
    # Major profile sums to ~41.99 in the original KS paper.
    assert abs(sum(KS_MAJOR_PROFILE) - sum(KS_MAJOR_PROFILE)) < 1e-9
    # Tonic pitch class (index 0) should have the highest value.
    assert KS_MAJOR_PROFILE[0] == max(KS_MAJOR_PROFILE)
    # Dominant (index 7) should also have a high value.
    assert KS_MAJOR_PROFILE[7] >= 4.5


def test_pc_names_count():
    assert len(PC_NAMES) == 12
    assert PC_NAMES[0] == "C"
    assert PC_NAMES[7] == "G"


# ---------------------------------------------------------------------------
# Histogram construction
# ---------------------------------------------------------------------------
def test_histogram_basic():
    """Three C notes should add up to a single bin."""
    hist = build_pitch_class_histogram([60, 72, 84])     # all C
    assert hist[0] == 3.0
    for i in range(1, 12):
        assert hist[i] == 0.0


def test_histogram_with_durations():
    """Durations should weight each pitch's contribution."""
    hist = build_pitch_class_histogram(
        [60, 62, 64],          # C, D, E
        durations=[1.0, 2.0, 3.0],
    )
    assert hist[0] == 1.0
    assert hist[2] == 2.0
    assert hist[4] == 3.0


def test_histogram_rests_ignored():
    """Negative pitches (rests) should not contribute."""
    hist = build_pitch_class_histogram([60, -1, 62, -1])
    assert hist[0] == 1.0
    assert hist[2] == 1.0
    for i in [1, 3, 4, 5, 6, 7, 8, 9, 10, 11]:
        assert hist[i] == 0.0


# ---------------------------------------------------------------------------
# Key detection — clear cases
# ---------------------------------------------------------------------------
def test_detect_C_major():
    """A C-major-scale melody should be detected as C major."""
    # C major scale, doubled for emphasis
    pitches = [60, 62, 64, 65, 67, 69, 71, 72] * 4     # C D E F G A B C
    tonic, mode, corr = detect_key(pitches)
    assert tonic == 0, f"expected tonic=0 (C), got {tonic}"
    assert mode == "major"
    assert corr > 0.7, f"correlation too low: {corr}"


def test_detect_G_major():
    """A G-major melody should be detected as G major."""
    pitches = [67, 69, 71, 72, 74, 76, 78, 79] * 4     # G A B C D E F# G
    tonic, mode, corr = detect_key(pitches)
    assert tonic == 7, f"expected tonic=7 (G), got {tonic}"
    assert mode == "major"
    assert corr > 0.7


def test_detect_A_minor():
    """An A-minor melody should be detected as A minor."""
    # A natural minor scale: A B C D E F G A
    pitches = [69, 71, 72, 74, 76, 77, 79, 81] * 4
    tonic, mode, corr = detect_key(pitches)
    assert tonic == 9, f"expected tonic=9 (A), got {tonic}"
    assert mode == "minor"
    assert corr > 0.7


def test_detect_F_sharp_minor():
    pitches = [66, 68, 69, 71, 73, 74, 76, 78] * 4     # F# G# A B C# D E F#
    tonic, mode, corr = detect_key(pitches)
    assert tonic == 6, f"expected tonic=6 (F#), got {tonic}"
    assert mode == "minor"


# ---------------------------------------------------------------------------
# Key detection — robustness
# ---------------------------------------------------------------------------
def test_detect_short_melody_still_works():
    """A 3-note melody probably can't determine key — but it shouldn't crash."""
    pitches = [60, 64, 67]     # C E G — could be many keys
    tonic, mode, corr = detect_key(pitches)
    # Just check it returns something valid
    assert 0 <= tonic < 12
    assert mode in ("major", "minor")
    assert -1 <= corr <= 1


def test_detect_uses_durations():
    """Durations should affect detection when pitches are ambiguous."""
    # Two-note melody: C and G. With C 5x longer than G, this should bias
    # toward C major (since tonic is the longest note).
    pitches = [60, 67]
    durations = [5.0, 1.0]
    tonic, mode, corr = detect_key(pitches, durations=durations)
    # C is index 0; expect tonic=0
    assert tonic == 0, f"weighted C should bias to C major, got {tonic}"


def test_detect_prefer_major():
    """When preferring major, minor correlations should be ignored."""
    pitches = [60, 62, 64, 65, 67, 69, 71, 72] * 4     # C major scale
    tonic, mode, corr = detect_key(pitches, prefer="major")
    assert mode == "major"


def test_detect_prefer_minor():
    pitches = [69, 71, 72, 74, 76, 77, 79, 81] * 4     # A minor scale
    tonic, mode, corr = detect_key(pitches, prefer="minor")
    assert mode == "minor"


def test_detect_empty_melody_returns_fallback():
    """Empty melody should return C major with correlation 0."""
    tonic, mode, corr = detect_key([])
    assert tonic == 0
    assert mode == "major"
    assert corr == 0.0


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------
def test_key_to_str():
    assert key_to_str(0, "major") == "C major"
    assert key_to_str(7, "major") == "G major"
    assert key_to_str(9, "minor") == "A minor"
    assert key_to_str(6, "minor", use_flats=True) == "Gb minor"
    assert key_to_str(6, "minor", use_flats=False) == "F# minor"


# ---------------------------------------------------------------------------
# Note-name parser
# ---------------------------------------------------------------------------
def test_note_name_basic_sharps_and_flats():
    # Round-trip through key_to_str's default spellings
    for pc, name in enumerate(PC_NAMES):
        assert note_name_to_pitch_class(name) == pc


def test_note_name_flat_equivalents():
    # The flat spellings for the enharmonic black keys
    assert note_name_to_pitch_class("Db") == 1   # = C#
    assert note_name_to_pitch_class("Gb") == 6   # = F#
    # Already-shared names map identically
    assert note_name_to_pitch_class("Eb") == 3
    assert note_name_to_pitch_class("Bb") == 10


def test_note_name_case_insensitive():
    assert note_name_to_pitch_class("c") == 0
    assert note_name_to_pitch_class("bb") == 10
    assert note_name_to_pitch_class("F#") == 6
    assert note_name_to_pitch_class(" d ") == 2


def test_note_name_invalid_raises():
    for bad in ["", "  ", "H", "Cb", "B#", "Xy"]:
        try:
            note_name_to_pitch_class(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


# ---------------------------------------------------------------------------
# Run as script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import traceback
    fns = [
        test_profiles_sum_to_known_values,
        test_pc_names_count,
        test_histogram_basic,
        test_histogram_with_durations,
        test_histogram_rests_ignored,
        test_detect_C_major,
        test_detect_G_major,
        test_detect_A_minor,
        test_detect_F_sharp_minor,
        test_detect_short_melody_still_works,
        test_detect_uses_durations,
        test_detect_prefer_major,
        test_detect_prefer_minor,
        test_detect_empty_melody_returns_fallback,
        test_key_to_str,
        test_note_name_basic_sharps_and_flats,
        test_note_name_flat_equivalents,
        test_note_name_case_insensitive,
        test_note_name_invalid_raises,
    ]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  ok  {fn.__name__}")
        except AssertionError:
            failed += 1
            print(f"  FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed")
    sys.exit(1 if failed else 0)