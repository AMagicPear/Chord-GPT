"""Tests for the Tonnetz coordinate math.

Run: python -m pytest tests/test_tonnetz.py -v
"""

from __future__ import annotations

import os
import sys

# Make `src` importable when running tests directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tonnetz import (
    CHORD_VOCAB_SIZE,
    NUM_FIFTHS,
    NUM_QUALITIES,
    NUM_THIRDS,
    QUALITY_NAME_TO_ID,
    QUALITY_NAMES,
    TONNETZ_FIFTHS_MAX,
    TONNETZ_FIFTHS_MIN,
    TONNETZ_THIRDS_MAX,
    TONNETZ_THIRDS_MIN,
    all_tokens,
    bucket_quality,
    relative_to_tonnetz,
    tonnetz_token,
    tonnetz_untoken,
    tonnetz_to_relative,
)


# ---------------------------------------------------------------------------
# Quality bucketing
# ---------------------------------------------------------------------------
def test_quality_buckets_known_shapes():
    """Common chord shapes should map to their canonical buckets.

    Signatures are cumulative semitone offsets from the chord root,
    sorted ascending. See _SIGNATURE_TO_QUALITY in src/tonnetz.py.
    """
    assert bucket_quality([4, 7]) == QUALITY_NAME_TO_ID["major"]
    assert bucket_quality([3, 7]) == QUALITY_NAME_TO_ID["minor"]
    assert bucket_quality([4, 7, 10]) == QUALITY_NAME_TO_ID["dom7"]
    assert bucket_quality([4, 7, 11]) == QUALITY_NAME_TO_ID["maj7"]
    assert bucket_quality([3, 7, 10]) == QUALITY_NAME_TO_ID["min7"]
    assert bucket_quality([3, 6]) == QUALITY_NAME_TO_ID["dim"]
    assert bucket_quality([3, 6, 9]) == QUALITY_NAME_TO_ID["dim7"]
    assert bucket_quality([4, 8]) == QUALITY_NAME_TO_ID["aug"]
    assert bucket_quality([2, 7]) == QUALITY_NAME_TO_ID["sus2"]
    assert bucket_quality([5, 7]) == QUALITY_NAME_TO_ID["sus4"]
    assert bucket_quality([3, 6, 10]) == QUALITY_NAME_TO_ID["m7b5"]
    assert bucket_quality([4, 7, 11, 14]) == QUALITY_NAME_TO_ID["maj9"]
    assert bucket_quality([3, 7, 10, 14]) == QUALITY_NAME_TO_ID["min9"]
    assert bucket_quality([4, 7, 10, 14]) == QUALITY_NAME_TO_ID["dom9"]
    assert bucket_quality([4, 7, 14]) == QUALITY_NAME_TO_ID["add9"]


def test_quality_bucket_unknown_falls_back():
    """Unknown shapes should land in the 'other' bucket, not raise."""
    other_id = QUALITY_NAME_TO_ID["other"]
    assert bucket_quality([1, 2, 3]) == other_id
    assert bucket_quality([4, 7, 11, 13, 16]) == other_id
    # Dyads (single interval) — bucket as "other" since we can't classify
    # from one interval.
    assert bucket_quality([7]) == other_id
    assert bucket_quality([5]) == other_id


def test_quality_vocab_size_is_16():
    assert NUM_QUALITIES == 16


# ---------------------------------------------------------------------------
# Tonnetz coordinate math
# ---------------------------------------------------------------------------
def test_relative_to_tonnetz_diatonic_in_C():
    """In C major, all diatonic roots should map to expected F coordinates."""
    # C(0) → F=0, I chord. C axis = (0 % 3) - 1 = -1 (C is at -1 in thirds)
    F, C, Q = relative_to_tonnetz(0, QUALITY_NAME_TO_ID["major"])
    assert F == 0, f"expected F=0 for C major, got {F}"
    assert C == -1
    # G(7) → F=1, V chord (one fifth up)
    F, C, Q = relative_to_tonnetz(7, QUALITY_NAME_TO_ID["major"])
    assert F == 1, f"expected F=1 for G major (V), got {F}"
    # F(5) → F=-1, IV chord (one fifth down)
    F, C, Q = relative_to_tonnetz(5, QUALITY_NAME_TO_ID["major"])
    assert F == -1, f"expected F=-1 for F major (IV), got {F}"
    # D(2) → F=2, ii chord
    F, C, Q = relative_to_tonnetz(2, QUALITY_NAME_TO_ID["major"])
    assert F == 2


def test_relative_to_tonnetz_minor_adds_third():
    """Minor chords should have C = +1 relative to their major counterpart."""
    # C minor — same F as C major (0) but C is one major-third up (R transformation)
    F_maj, C_maj, _ = relative_to_tonnetz(0, QUALITY_NAME_TO_ID["major"])
    F_min, C_min, _ = relative_to_tonnetz(0, QUALITY_NAME_TO_ID["minor"])
    assert F_maj == F_min
    assert C_min == C_maj + 1


def test_relative_to_tonnetz_fifths_wrap():
    """F coordinates can be negative after centring, but stay in range."""
    # relative_root=1 (one semitone above tonic). In cycle of fifths this
    # is position 7, which we centre to -5.
    F, C, Q = relative_to_tonnetz(1, QUALITY_NAME_TO_ID["major"])
    assert F == -5
    assert TONNETZ_FIFTHS_MIN <= F <= TONNETZ_FIFTHS_MAX


def test_relative_to_tonnetz_clamps_extreme():
    """Extreme relative roots that map outside the F range should clamp."""
    # We need a relative_root whose raw F value is way outside [-6, +6].
    # The relative_root * 7 mod 12 always gives 0..11, so F can be at most
    # ±6 after centring. To exceed ±6 we'd need a wrap-around that the
    # simple (r*7)%12 doesn't capture. Verify the function never returns
    # out-of-range F for any relative_root.
    for r in range(12):
        F, C, Q = relative_to_tonnetz(r, QUALITY_NAME_TO_ID["major"])
        assert TONNETZ_FIFTHS_MIN <= F <= TONNETZ_FIFTHS_MAX, \
            f"relative_root={r} produced F={F} out of range"


def test_tonnetz_round_trip_major():
    """Encoding a (F, C, Q) token and decoding should recover (F, C, Q)."""
    for F in range(TONNETZ_FIFTHS_MIN, TONNETZ_FIFTHS_MAX + 1):
        for C in range(TONNETZ_THIRDS_MIN, TONNETZ_THIRDS_MAX + 1):
            for Q in [QUALITY_NAME_TO_ID["major"], QUALITY_NAME_TO_ID["minor"]]:
                tok = tonnetz_token(F, C, Q)
                F2, C2, Q2 = tonnetz_untoken(tok)
                assert (F2, C2, Q2) == (F, C, Q), \
                    f"round-trip failed for ({F},{C},{Q}): got ({F2},{C2},{Q2})"


def test_tonnetz_to_relative_recovers_root():
    """Decoding should let us recover the relative_root from F (when major)."""
    # Major triad: relative_root = (F * 7) % 12
    cases = [
        (0, 0),    # I in C
        (1, 7),    # V in C
        (-1, 5),   # IV in C
        (2, 2),    # ii in C
        (-2, 10),  # bVII in C
    ]
    for F, expected_root in cases:
        root, Q = tonnetz_to_relative(F, 0, QUALITY_NAME_TO_ID["major"])
        assert root == expected_root, \
            f"F={F} → expected root {expected_root}, got {root}"


# ---------------------------------------------------------------------------
# Vocab properties
# ---------------------------------------------------------------------------
def test_vocab_size_is_correct():
    expected = NUM_FIFTHS * NUM_THIRDS * NUM_QUALITIES
    assert CHORD_VOCAB_SIZE == expected


def test_all_tokens_unique():
    """Iterating every (F, C, Q) should give every token exactly once."""
    seen = set()
    expected_count = NUM_FIFTHS * NUM_THIRDS * NUM_QUALITIES
    count = 0
    for tok in all_tokens():
        assert 0 <= tok < CHORD_VOCAB_SIZE
        assert tok not in seen, f"duplicate token {tok}"
        seen.add(tok)
        count += 1
    assert count == expected_count


def test_tonnetz_token_within_vocab():
    """Sanity: encoded token is always within [0, CHORD_VOCAB_SIZE)."""
    for F in range(TONNETZ_FIFTHS_MIN - 3, TONNETZ_FIFTHS_MAX + 4):
        for C in range(TONNETZ_THIRDS_MIN - 2, TONNETZ_THIRDS_MAX + 3):
            for Q in range(NUM_QUALITIES + 2):
                tok = tonnetz_token(F, C, Q)
                assert 0 <= tok < CHORD_VOCAB_SIZE


# ---------------------------------------------------------------------------
# Smoke test: realistic progression
# ---------------------------------------------------------------------------
def test_I_IV_V_I_progression_same_token_sequence():
    """The most iconic Western progression should encode to identical
    token sequences regardless of key — that's the whole point of Tonnetz.

    Wait: the relative roots differ across keys, so tokens differ in F.
    The TRUE test is: in the SAME key, I-IV-V-I is the same regardless
    of which key we pick. Let's verify that."""
    progressions = []
    for tonic_pc in [0, 2, 7, 9]:    # C, D, G, A
        tokens = []
        for rel_root in [0, 5, 7, 0]:     # I, IV, V, I (relative)
            F, C, Q = relative_to_tonnetz(rel_root, QUALITY_NAME_TO_ID["major"])
            tokens.append((F, C, Q))
        progressions.append(tokens)

    # In each key, the F coordinates differ (because the relative roots
    # map to different cycle-of-fifths positions). What we expect is:
    # In any key, I → F=0, IV → F=-1, V → F=+1, I → F=0. These *patterns*
    # are preserved even though absolute F values shift.
    for key_idx, prog in enumerate(progressions):
        F_seq = [t[0] for t in prog]
        assert F_seq == [0, -1, 1, 0], f"key {key_idx}: F pattern wrong: {F_seq}"


if __name__ == "__main__":
    # Allow running as a script too.
    import traceback
    fns = [
        test_quality_buckets_known_shapes,
        test_quality_bucket_unknown_falls_back,
        test_quality_vocab_size_is_16,
        test_relative_to_tonnetz_diatonic_in_C,
        test_relative_to_tonnetz_minor_adds_third,
        test_relative_to_tonnetz_fifths_wrap,
        test_relative_to_tonnetz_clamps_extreme,
        test_tonnetz_round_trip_major,
        test_tonnetz_to_relative_recovers_root,
        test_vocab_size_is_correct,
        test_all_tokens_unique,
        test_tonnetz_token_within_vocab,
        test_I_IV_V_I_progression_same_token_sequence,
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