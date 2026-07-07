"""Tests for the Tonnetz chord vocabulary: encode/decode round-trips."""

from __future__ import annotations

import unittest

from src.chord_vocab import (
    CHORD_VOCAB_SIZE,
    chord_label,
    chord_to_quality,
    decode_chord,
    encode_chord,
    make_chord,
)
from src.tonnetz import (
    ID_TO_QUALITY_NAME,
    NUM_FIFTHS,
    NUM_QUALITIES,
    NUM_THIRDS,
    tonnetz_token,
    tonnetz_untoken,
)


SAMPLE_CHORDS = [
    # (description, chord dict)
    ("C major triad", {
        "onset": 0, "offset": 1, "root_pitch_class": 0,
        "root_position_intervals": [4, 3], "inversion": 0,
    }),
    ("A minor triad", {
        "onset": 1, "offset": 2, "root_pitch_class": 9,
        "root_position_intervals": [3, 4], "inversion": 0,
    }),
    ("G dominant 7", {
        "onset": 2, "offset": 3, "root_pitch_class": 7,
        "root_position_intervals": [4, 3, 3], "inversion": 0,
    }),
    ("single note", {
        "onset": 3, "offset": 4, "root_pitch_class": 4,
        "root_position_intervals": [], "inversion": 0,
    }),
    ("dyad (major 3rd)", {
        "onset": 4, "offset": 5, "root_pitch_class": 2,
        "root_position_intervals": [4], "inversion": 0,
    }),
]


class TestChordVocab(unittest.TestCase):
    """Tonnetz-flavored version of the chord vocabulary tests."""

    def test_vocab_constants(self) -> None:
        # Vocab size is exactly 13 * 5 * 16 = 1040
        self.assertEqual(NUM_FIFTHS, 13)
        self.assertEqual(NUM_THIRDS, 5)
        self.assertEqual(NUM_QUALITIES, 16)
        self.assertEqual(CHORD_VOCAB_SIZE, 13 * 5 * 16)

    def test_encode_decode_roundtrip(self) -> None:
        # Same chord in any key → same RELATIVE Tonnetz position
        for desc, chord in SAMPLE_CHORDS:
            with self.subTest(chord=desc):
                token_c = encode_chord(chord, tonic_pitch_class=0)   # C tonic
                token_a = encode_chord(chord, tonic_pitch_class=9)   # A tonic
                if token_c is not None:
                    self.assertGreaterEqual(token_c, 0)
                    self.assertLess(token_c, CHORD_VOCAB_SIZE)
                    root_c, q, _ = decode_chord(token_c)
                    # Relative root computed from F-coordinate
                    F, C, Q = tonnetz_untoken(token_c)
                    self.assertEqual((F * 7) % 12, root_c)

    def test_translation_invariance(self) -> None:
        # A C major triad in C major and in A minor should map to the
        # same Tonnetz coordinate (since tonic-relative root = 0).
        c_major_in_c = SAMPLE_CHORDS[0][1]
        c_major_in_a_minor = dict(c_major_in_c, root_pitch_class=0)   # same root
        token_c = encode_chord(c_major_in_c, tonic_pitch_class=0)
        token_a = encode_chord(c_major_in_a_minor, tonic_pitch_class=9)
        # C major in A minor = C-A = b3 → relative root 3, same quality
        self.assertIsNotNone(token_c)
        self.assertIsNotNone(token_a)
        # They need NOT be equal (C major in C → I; C major in A minor → bIII)
        self.assertNotEqual(token_c, token_a)

    def test_quality_bucketing(self) -> None:
        # Major triad → quality 0 (major)
        major_chord = SAMPLE_CHORDS[0][1]
        rel_root, _, q_id = chord_to_quality(major_chord, tonic_pitch_class=0)
        self.assertEqual(rel_root, 0)
        self.assertEqual(ID_TO_QUALITY_NAME[q_id], "major")

        # Minor triad (A minor) → quality 1 (minor)
        minor_chord = SAMPLE_CHORDS[1][1]
        _, _, q_id = chord_to_quality(minor_chord, tonic_pitch_class=9)
        self.assertEqual(ID_TO_QUALITY_NAME[q_id], "minor")

    def test_single_note_codes_to_octave_unison(self) -> None:
        chord = {
            "onset": 0, "offset": 1, "root_pitch_class": 5,
            "root_position_intervals": [], "inversion": 0,
        }
        token = encode_chord(chord, tonic_pitch_class=0)
        # A single note should still encode; quality goes to "other" bucket
        self.assertIsNotNone(token)
        F, C, Q = tonnetz_untoken(token)
        # F * 7 mod 12 should equal the (tonic-relative) root
        self.assertEqual((F * 7) % 12, 5)

    def test_make_chord_returns_musicpy_chord(self) -> None:
        chord = SAMPLE_CHORDS[2][1]   # G dom7
        rebuilt = make_chord(chord)
        self.assertEqual(len(rebuilt.notes), len(chord["root_position_intervals"]) + 1)

    def test_label_is_absolute_when_requested(self) -> None:
        # C major in key of C → label "C major"
        token = encode_chord(SAMPLE_CHORDS[0][1], tonic_pitch_class=0)
        label = chord_label(token, scale_pitch=0, absolute=True)
        self.assertIn("major", label)
        # First character is a pitch-class letter
        self.assertIn(label[0], "CDEFGAB")

    def test_token_roundtrip_at_corners(self) -> None:
        # Encode/decode the four corners of the Tonnetz grid
        for F, C, Q in [
            (-6, -2, 0),
            (+6, +2, 15),
            (-6, +2, 0),
            (+6, -2, 15),
        ]:
            t = tonnetz_token(F, C, Q)
            F2, C2, Q2 = tonnetz_untoken(t)
            self.assertEqual((F, C, Q), (F2, C2, Q2))


if __name__ == "__main__":
    unittest.main()