"""Tests for the chord vocabulary: encoding/decoding round-trips."""

from __future__ import annotations

import unittest

from src.chord_vocab import (
    INTERVAL_VOCAB_SIZE,
    NUM_CHORD_TYPES,
    NUM_INTERVALS,
    NUM_POLYCHORDS,
    VOCAB_SIZE,
    decode_chord,
    encode_chord,
    encode_chord_interval,
    make_chord,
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

    def test_vocab_constants(self) -> None:
        self.assertEqual(NUM_INTERVALS, 22)
        self.assertEqual(NUM_CHORD_TYPES, 61)
        self.assertEqual(NUM_POLYCHORDS, 12)
        self.assertEqual(INTERVAL_VOCAB_SIZE, NUM_INTERVALS + NUM_CHORD_TYPES + NUM_POLYCHORDS)
        self.assertEqual(VOCAB_SIZE, INTERVAL_VOCAB_SIZE * 12)

    def test_encode_decode_roundtrip(self) -> None:
        for desc, chord in SAMPLE_CHORDS:
            with self.subTest(chord=desc):
                token = encode_chord(chord)
                self.assertIsNotNone(token, f"failed to encode {desc}")
                self.assertGreaterEqual(token, 0)
                self.assertLess(token, VOCAB_SIZE)
                root, decoded = decode_chord(token)
                self.assertEqual(root, chord["root_pitch_class"])

    def test_root_pitch_offset(self) -> None:
        chord = SAMPLE_CHORDS[0][1]  # C major
        token = encode_chord(chord)
        self.assertEqual(token // INTERVAL_VOCAB_SIZE, 0)
        # Same interval pattern at root pitch 7 -> token offset by 7 blocks
        rel_rooted = dict(chord, root_pitch_class=7)
        token7 = encode_chord(rel_rooted)
        self.assertEqual(token7 // INTERVAL_VOCAB_SIZE, 7)
        self.assertEqual(token7 % INTERVAL_VOCAB_SIZE, token % INTERVAL_VOCAB_SIZE)

    def test_single_note_codes_to_zero(self) -> None:
        chord = {
            "onset": 0, "offset": 1, "root_pitch_class": 5,
            "root_position_intervals": [], "inversion": 0,
        }
        interval_code = encode_chord_interval(chord)
        self.assertEqual(interval_code, 0)

    def test_make_chord_returns_musicpy_chord(self) -> None:
        chord = SAMPLE_CHORDS[2][1]
        rebuilt = make_chord(chord)
        self.assertEqual(len(rebuilt.notes), len(chord["root_position_intervals"]) + 1)


if __name__ == "__main__":
    unittest.main()